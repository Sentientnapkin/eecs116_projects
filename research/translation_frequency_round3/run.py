#!/usr/bin/env python3
"""Bounded cached fusion diagnostic varying delivery cadence only.

Reuses immutable learned K10 predictions and explicit local-oracle K10 labels.
No neural inference is performed. One flight/arm is built and scored at a time.
"""
import hashlib, json, os, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ADAPTER = ROOT / 'research/stage2_translation_adapter'
PY = ROOT.parent / 'venv-teacher/bin/python'
LEARNED = ADAPTER / 'artifacts/val_predictions.json'
ORACLE = ADAPTER / 'artifacts/local_oracle/gt_k10_labels.json'
BASE_STATUS = ADAPTER / 'artifacts/fusion_status.json'
ORACLE_STATUS = ADAPTER / 'artifacts/local_oracle/sigma_0p35/fusion_status.json'
RESULT = HERE / 'results.json'
STATUS = HERE / 'status.json'
RUNLOG = HERE / 'run.log'
INTERVALS = (20, 40) # 1.0 s and 2.0 s at 20 Hz; K10 measurement remains 0.5 s.
FLIGHTS = {'forest':'s3v3va-fo-9300553','room':'s3v3va-ro-9300205','warehouse':'s3v3va-wa-h9500095'}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc(): return datetime.now(timezone.utc).isoformat()
def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)
def log(msg):
    line=f'[{utc()}] {msg}'
    print(line, flush=True)
    with RUNLOG.open('a') as f: f.write(line+'\n')

def load_state():
    if RESULT.exists(): return json.loads(RESULT.read_text())
    return {
      'schema':'translation-frequency-round3-v1', 'status':'running',
      'scope':'local cached-prediction fusion diagnostic; no neural inference; local oracle is target-only and inference-ineligible',
      'measurement_horizon_frames':10, 'measurement_horizon_seconds':0.5,
      'clone_policy':{'AN_ACE':0,'CLONE_EVERY':10,'MAX_CLONES':8},
      'delivery_intervals':{'20':{'seconds':1.0,'expected_events':59},'40':{'seconds':2.0,'expected_events':29}},
      'learned_prediction_artifact':str(LEARNED), 'learned_prediction_sha256':sha(LEARNED),
      'checkpoint_sha256':json.loads(LEARNED.read_text()).get('checkpoint_sha256'),
      'oracle_label_artifact':str(ORACLE), 'oracle_label_sha256':sha(ORACLE),
      'oracle_inference_eligible':False, 'oracle_deployment_eligible':False,
      'sigma_m':0.35, 'cpu_workers':1, 'arms':{}, 'started_utc':utc()
    }

def main():
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ADAPTER))
    import fusion_harness as fh
    from research.single_model.run_variant import run_guest_fast
    learned=json.loads(LEARNED.read_text()); oracle=json.loads(ORACLE.read_text())
    if learned.get('split')!='frozen-24-VAL' or learned.get('checkpoint_sha256')!=json.loads(BASE_STATUS.read_text()).get('checkpoint_sha256'):
        raise RuntimeError('learned artifact/checkpoint mismatch')
    if oracle.get('split')!='frozen-24-VAL-local-oracle-label' or oracle.get('inference_eligible') is not False or oracle.get('deployment_eligible') is not False:
        raise RuntimeError('local oracle provenance/eligibility gate failed')
    if oracle.get('pair_count') != 357: raise RuntimeError('oracle target rows are not the expected 3x119')
    base=json.loads(BASE_STATUS.read_text()); oracle_base=json.loads(ORACLE_STATUS.read_text())
    if base.get('status')!='complete' or oracle_base.get('status')!='complete': raise RuntimeError('frozen .5 s control statuses incomplete')
    controls={}
    for flight in FLIGHTS.values():
        learned_ctl=base['arms'][f'{flight}/same_policy_no_measurement']
        oracle_ctl=oracle_base['arms'][f'{flight}/same_policy_no_measurement']
        if abs(learned_ctl['ate_full_m']-oracle_ctl['ate_full_m'])>1e-12:
            raise RuntimeError(f'{flight}: existing learned/oracle no-measurement controls differ')
        controls[flight]={'ate_full_m':learned_ctl['ate_full_m'],'score_path':learned_ctl['score_path'],'source':'reused existing same-policy no-measurement control; unchanged by delivery cadence'}
    state=load_state(); atomic(STATUS, {'status':'running','updated_utc':utc(),'current':'preflight complete','cpu_workers':1})
    # Audit the frozen 0.5s baseline before running lower cadences. Its controls
    # have CACHED_ON=0 but retain scheduled RT_EVENT logs, so disabled updates,
    # schedule omissions, and missing target delivery are distinct quantities.
    reference={}
    base_pairs=[(k,k-10) for k in range(10,1200,10)]
    for kind, status in [('learned',base),('perfect_gt_sigma035',oracle_base)]:
      measurement_arm='cached_translation' if kind=='learned' else 'oracle_translation'
      reference[kind]={}
      for flight in FLIGHTS.values():
        measured=status['arms'][f'{flight}/{measurement_arm}']
        ctl=status['arms'][f'{flight}/same_policy_no_measurement']
        if measured.get('event_pairs')!=[list(x) for x in base_pairs]:
            raise RuntimeError(f'{kind}/{flight}: frozen 0.5s measured event list mismatch')
        score=Path(ctl['score_path'])
        logs=list((score.parent/flight/'report/logs').glob('*/stderr.txt'))
        if len(logs)!=1: raise RuntimeError(f'{kind}/{flight}: 0.5s control stderr missing')
        stderr=logs[0].read_text(errors='replace')
        disabled_events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',stderr,re.M)]
        missing=re.findall(r'^RT_SKIP (.*)$',stderr,re.M)
        if disabled_events!=base_pairs or missing:
            raise RuntimeError(f'{kind}/{flight}: disabled-control schedule/missing-delivery audit failed')
        reference[kind][flight]={
          'delivery_interval_frames':10,'delivery_interval_seconds':0.5,
          'ate_full_m':measured['ate_full_m'],'paired_delta_vs_control_m':status['arms'][f'{flight}/paired_delta_m'],
          'event_pairs':measured['event_pairs'],'scheduled_delivery_count':len(disabled_events),
          'schedule_skipped_count':0,'disabled_measurement_count':len(disabled_events),
          'missing_delivery_count':0,'reused_control_ate_full_m':ctl['ate_full_m']
        }
    state['reference_0p5s']=reference
    # Import harness unchanged, then add explicit schedule-skip and delivery-miss records
    # in the private generated cached branch. The prediction header still contains all
    # exact K10 rows; the compiled scheduler selects only k multiples of cadence.
    orig_patch=fh.patch_source
    def patch_with_diagnostics(dst):
        orig_patch(dst)
        s=Path(dst).read_text()
        needle='if(k>0 && or_sched(k,OR_RT_EV,OR_RT_EV,1<<30)) {'
        if needle not in s: raise RuntimeError('could not instrument private cached source schedule gate')
        s=s.replace(needle, '''if(k>0 && k%10==0 && !or_sched(k,OR_RT_EV,OR_RT_EV,1<<30)) fprintf(stderr,"RT_SCHEDULE_SKIP %d %d\\n",k,k-10);\n if(k>0 && or_sched(k,OR_RT_EV,OR_RT_EV,1<<30)) {''',1)
        s=s.replace('fprintf(stderr,"RT_SKIP %d %d\\n",k,target); return;', 'fprintf(stderr,"RT_MISSING_DELIVERY %d %d matches=%d valid=%d\\n",k,target,matches,(int)cached_prediction_valid[k]); return;',1)
        Path(dst).write_text(s)
    fh.patch_source=patch_with_diagnostics
    # This is the exact same flag set as the original harness except cadence.
    baseflags=(fh.SEB/'gen3/agents/anchors/builds/snace6e1/flags.txt').read_text().strip()
    common=' '.join(x for x in baseflags.split() if not x.startswith(('AN_ACE=','AN_DTH=','AN_CEF=')))+' AN_ACE=0 CLONE_EVERY=10 MAX_CLONES=8 OR=1 OR_CACHED=1 OR_RT_ON=1 OR_RT_SPAN=10 OR_RT_ABS=0.35 OR_RT_EXACT_AGE=1 OR_NK=0 OR_SCALE=0 OR_VEL_ON=0 OR_GRAV_ON=0 OR_BG_ON=0 OR_BA_ON=0 OR_ROT_ON=0 OR_DZ_ON=0 OR_ALT_ON=0 OR_POS_ON=0'
    expected={n:[(k,k-10) for k in range(n,1200,n)] for n in INTERVALS}
    skipped={n:[(k,k-10) for k in range(10,1200,10) if k%n] for n in INTERVALS}
    for cadence in INTERVALS:
      for arm,artifact,local_oracle in [('learned',LEARNED,False),('perfect_gt_sigma035',ORACLE,True)]:
       for flight in FLIGHTS.values():
        key=f'{cadence}/{arm}/{flight}'
        if key in state['arms'] and state['arms'][key].get('status')=='complete': continue
        log(f'START {key}')
        header=fh.make_header(json.loads(artifact.read_text()),flight)
        outroot=HERE/'artifacts'/f'{cadence}frames'/arm
        pool=outroot/flight/'pool'; pool.mkdir(parents=True,exist_ok=True)
        ziplink=pool/f'{flight}.zip'; ziplink.unlink(missing_ok=True)
        srczip=fh.KEEP/f'{flight}.zip'
        if not srczip.is_file(): raise RuntimeError(f'missing cached VAL archive: {srczip}')
        ziplink.symlink_to(srczip.resolve())
        flags=common+f' OR_RT_EV={cadence} CACHED_ON=1'
        wasm=fh.build(flight,header,'cached_translation',flags,output_root=outroot)
        score=run_guest_fast(wasm,pool,outroot/'runs',workers=1,name=f'{flight}_{arm}_every{cadence}')
        scored=json.loads(score.read_text()); rows=scored.get('rows',[])
        if len(rows)!=1 or not rows[0].get('completed') or rows[0].get('failure') or rows[0].get('ate_full') is None or rows[0].get('filled_full',0):
            raise RuntimeError(f'{key}: trajectory incomplete: {rows[:1]}')
        logs=list((score.parent/flight/'report/logs').glob('*/stderr.txt'))
        if len(logs)!=1: raise RuntimeError(f'{key}: expected one stderr log, got {len(logs)}')
        stderr=logs[0].read_text(errors='replace')
        events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',stderr,re.M)]
        skips=[tuple(map(int,x)) for x in re.findall(r'^RT_SCHEDULE_SKIP (\d+) (\d+)$',stderr,re.M)]
        misses=re.findall(r'^RT_MISSING_DELIVERY (.*)$',stderr,re.M)
        if events!=expected[cadence]: raise RuntimeError(f'{key}: event pairs mismatch expected={len(expected[cadence])} actual={len(events)}')
        if skips!=skipped[cadence]: raise RuntimeError(f'{key}: scheduled-skip pairs mismatch expected={len(skipped[cadence])} actual={len(skips)}')
        if misses: raise RuntimeError(f'{key}: missing exact deliveries={misses[:5]}')
        ctl=controls[flight]['ate_full_m']; ate=float(rows[0]['ate_full'])
        state['arms'][key]={
          'status':'complete','interval_frames':cadence,'interval_seconds':cadence/20,
          'delivery_pairs':events,'delivery_count':len(events),
          'schedule_skipped_pairs':skips,'schedule_skipped_count':len(skips),
          'missing_delivery_pairs':misses,'missing_delivery_count':len(misses),
          'disabled_measurement_count':0,'ate_full_m':ate,'reused_control_ate_full_m':ctl,
          'paired_delta_vs_same_policy_m':ate-ctl,'control':controls[flight],
          'score_path':str(score),'stderr_path':str(logs[0]),'wasm_path':str(wasm),'wasm_sha256':sha(wasm),
          'measurement_source':'explicit local oracle target artifact; inference-ineligible' if local_oracle else 'frozen causal learned prediction artifact',
          'workers':1,'completed_utc':utc()
        }
        state['last_completed_utc']=utc(); atomic(RESULT,state)
        atomic(STATUS,{'status':'running','updated_utc':utc(),'last_completed':key,'arms_complete':len(state['arms']),'arms_expected':12,'cpu_workers':1})
        log(f'COMPLETE {key} ate={ate:.6f} control={ctl:.6f} delta={ate-ctl:+.6f} events={len(events)} skipped={len(skips)} missing={len(misses)}')
    state['status']='complete'; state['completed_utc']=utc()
    for cadence in INTERVALS:
      for flight in FLIGHTS.values():
        k1=f'{cadence}/learned/{flight}'; k2=f'{cadence}/perfect_gt_sigma035/{flight}'
        if state['arms'][k1]['delivery_pairs']!=state['arms'][k2]['delivery_pairs']:
          raise RuntimeError(f'{flight}/{cadence}: learned and GT final event lists differ')
    state['interpretation']='Descriptive cadence diagnostic only; 0.5s K10 estimates remain temporally correlated. A lower cadence may reduce repeated updates but cannot establish decorrelation or solve correlated prediction error.'
    atomic(RESULT,state); atomic(STATUS,{'status':'complete','updated_utc':utc(),'arms_complete':len(state['arms']),'arms_expected':12,'cpu_workers':1})
    log('ALL ARMS COMPLETE')
if __name__=='__main__': main()
