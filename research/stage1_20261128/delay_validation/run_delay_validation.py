#!/usr/bin/env python3
"""Resumable 24-flight fixed-five exact-pair delay validation."""
import hashlib,json,os,re,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STAGE=ROOT.parent
S=Path('/data/backups/rganapa/Sebastian'); G=S/'gen3'; EECS=S/'eecs116_projects'
PY=S/'venv-teacher/bin/python'; MAN=G/'research/round4_20261127/strong/screen_manifest.json'
BASE=G/'agents/anchors/builds/snace6e1/solution.wasm'
BASE_SCORE=EECS/'research/stage1_20261128/small_cnn/evals/screen/baseline-1a169f28/scores.json'
F5=STAGE/'schedule_export/fixed5'; THREE=F5/'3class'
CTRL=G/'research/i3/builds/s1sched_fixed5_control/solution.wasm'
EXP=G/'research/i3/builds/s1sched_fixed5_export/solution.wasm'
FLAGS=(G/'agents/anchors/builds/snace6e1/flags.txt').read_text().strip()+' AN_ACE=1 AN_DTH=0 AN_CEF=5'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
 p=Path(p); q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n'); q.replace(p)
def loadscore(p,wasm,eps):
 d=json.loads(Path(p).read_text()); rows=d.get('rows',[])
 if d.get('guest',{}).get('sha256')!=sha(wasm) or len(rows)!=len(eps): raise RuntimeError(f'invalid score identity/row count {p}')
 by={r.get('episode'):r for r in rows}
 if set(by)!=set(eps) or any(r.get('error') or r.get('ate_full') is None or r.get('filled_full',0) for r in rows): raise RuntimeError(f'incomplete score rows {p}')
 return d,by
def logs_for(score,eps):
 out={}
 for e in eps:
  fs=list((Path(score).parent/e/'report/logs').glob('*/stderr.txt'))
  if len(fs)!=1: raise RuntimeError(f'{e}: expected exactly one stderr, got {len(fs)}')
  out[e]=fs[0].read_text(errors='replace')
 return out
def atomic_status(st): atomic(ROOT/'status.json',st)
def main():
 import fcntl
 lock=(ROOT/'run.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import numpy as np
 sys.path.insert(0,str(EECS)); from research.single_model import run_variant as rv
 sys.path.insert(0,str(STAGE/'schedule_export')); import run_schedule_export as common
 common.ROOT=ROOT; common.POOL=ROOT/'pool'; common.FLAGS=FLAGS
 manifest=json.loads(MAN.read_text())
 if len(manifest)!=24: raise RuntimeError('manifest must contain 24 episodes')
 classes={c:sum(r['cls']==c for r in manifest) for c in ('forest','room','warehouse')}
 if classes!={'forest':8,'room':8,'warehouse':8}: raise RuntimeError(f'unbalanced manifest: {classes}')
 pool=ROOT/'pool'; pool.mkdir(exist_ok=True)
 for q in pool.iterdir():
  if q.is_symlink() or q.is_file(): q.unlink()
 for r in manifest: (pool/(Path(r['source']).name)).symlink_to(Path(r['source']).resolve())
 eps=[Path(r['source']).stem for r in manifest]
 inputs={Path(r['source']).stem:sha(r['source']) for r in manifest}
 if any(not (pool/(e+'.zip')).is_file() for e in eps): raise RuntimeError('missing local ZIP')
 st={'status':'running','started':time.time(),'scope':'24 balanced cached flights; fixed-five backend; zero injected noise; assumed sigma 0.002m','manifest':str(MAN),'manifest_sha256':sha(MAN),'classes':classes,'episodes':eps,'input_zip_sha256':inputs,'backend':'AN_ACE=1 AN_DTH=0 AN_CEF=5','delay_frames':[0,4],'pair_rule':'(k-10,k), k=10,20,...,1190','workers':2,'arms':{}}
 atomic_status(st)
 # Original baseline reuse is gated by artifact, exact episode set, and archive bytes.
 bdata,base=loadscore(BASE_SCORE,BASE,eps)
 if bdata.get('guest',{}).get('video') is not False: raise RuntimeError('cached baseline evaluator provenance mismatch')
 archives={Path(x).name:x for x in bdata['guest']['archives']}
 if set(archives)!={e+'.zip' for e in eps}: raise RuntimeError('baseline archive set mismatch')
 for r in manifest:
  q=Path(archives[Path(r['source']).name])
  if sha(q)!=inputs[Path(r['source']).stem]: raise RuntimeError('baseline ZIP hash mismatch')
 st['original_baseline']={'score':str(BASE_SCORE),'wasm_sha256':sha(BASE),'archive_hashes_exact':True,'ates':{e:base[e]['ate_full'] for e in eps}}; atomic_status(st)
 # Matched backend control and exporter. Export rows are frozen before active arms.
 cp=rv.run_guest_fast(CTRL,pool,ROOT/'runs',workers=2,name='delay24_fixed5_control')
 _,ctrl=loadscore(cp,CTRL,eps)
 st['arms']['fixed5_control']={'score':str(cp),'wasm_sha256':sha(CTRL),'ates':{e:ctrl[e]['ate_full'] for e in eps}}; atomic_status(st)
 xp=rv.run_guest_fast(EXP,pool,ROOT/'runs',workers=2,name='delay24_fixed5_export')
 _,ex=loadscore(xp,EXP,eps); logs=logs_for(xp,eps)
 audits={}
 for e,txt in logs.items():
  maps=[tuple(map(int,x)) for x in re.findall(r'S1FIX5MAP (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
  misses=re.findall(r'S1FIX5MISS (\d+) (\d+) (\d+)',txt)
  expected=[(k,k-10,k) for k in range(10,1191,10)]
  exact=[x for x in maps if x[:3] in expected]
  if len(exact)!=119 or misses: raise RuntimeError(f'{e} exporter coverage invalid ({len(exact)}/119, misses {len(misses)})')
  if ctrl[e]['ate_full']!=ex[e]['ate_full']: raise RuntimeError(f'{e} control/exporter inert ATE mismatch')
  audits[e]={'maps':[{'generation_raw_frame':k,'reference_raw_frame':a,'current_raw_frame':b,'reference_clone_id_at_export':c,'current_clone_id_at_export':d} for k,a,b,c,d in exact],'misses':misses}
 frozen={'schema':'stage1-delay-validation-24-v1','backend':st['backend'],'episodes':eps,'episode_class':{Path(r['source']).stem:r['cls'] for r in manifest},'input_zip_sha256':inputs,'original_baseline_wasm_sha256':sha(BASE),'fixed5_control_wasm_sha256':sha(CTRL),'export_wasm_sha256':sha(EXP),'export_source_sha256':sha(G/'research/i3/builds/s1sched_fixed5_export/src/solution.c'),'export_audit':audits,'pairs_per_episode':119,'pair_rule':'(k-10,k), k=10,20,...,1190','delay_frames':[0,4],'noise':'zero injected; EKF assumed sd=0.002m','ground_truth':'generation only after exact raw-frame endpoint resolution','delivery':'exact clone IDs and exact raw-frame mappings'}
 raw=(json.dumps(frozen,indent=2,sort_keys=True)+'\n').encode(); fp=ROOT/'frozen_manifest.json'; fp.write_bytes(raw); fsha=hashlib.sha256(raw).hexdigest()
 atomic(ROOT/'FROZEN_RECEIPT.json',{'manifest_sha256':fsha,'bytes':len(raw),'frozen_before_active_arms':True,'episodes':eps,'pairs_per_episode':119})
 st.update(schedule_sha256=fsha,schedule_frozen=True,export_score=str(xp),export_wasm_sha256=sha(EXP),export_source_sha256=frozen['export_source_sha256'],export_control_exact_identity=True,original_baseline_control_comparison={'mean_baseline':float(np.mean([base[e]['ate_full'] for e in eps])),'mean_fixed5_control':float(np.mean([ctrl[e]['ate_full'] for e in eps]))}); atomic_status(st)
 rows=[{'generation_raw_frame':k,'reference_raw_frame':k-10,'current_raw_frame':k} for k in range(10,1191,10)]
 for delay in (0,4):
  src=common.make_replay_source(common.patch_export(),rows,delay,1199); rp=ROOT/f'source_d{delay}.c'; rp.write_text(src)
  wasm=common.build(f's1delay24_d{delay}',rp,'OR=1 S1_REPLAY=1 OR_RT_ON=0')
  score=rv.run_guest_fast(wasm,pool,ROOT/'runs',workers=2,name=f'delay24_d{delay}')
  _,scores=loadscore(score,wasm,eps); logs=logs_for(score,eps); per={}; okall=True
  for e,txt in logs.items():
   ev=[dict(gen=int(a),ref_raw=int(b),cur_raw=int(c),ref_id=int(d),cur_id=int(x),due=int(f)) for a,b,c,d,x,f in re.findall(r'S1REPLAYGEN (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
   miss=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c)) for a,b,c in re.findall(r'S1REPLAYGENMISS (\d+) (\d+) (\d+)',txt)]
   applied=[dict(frame=int(a),ref_id=int(b),cur_id=int(c),ref_raw=int(d),cur_raw=int(x)) for a,b,c,d,x in re.findall(r'S1REPLAYAPPLY (\d+) (\d+) (\d+) (\d+) (\d+)',txt)]
   drops=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),reason=int(d)) for a,b,c,d in re.findall(r'S1REPLAYDROP (\d+) (-?\d+) (-?\d+) (\d+)',txt)]
   pending=[dict(frame=int(a),ref_raw=int(b),cur_raw=int(c),due=int(d)) for a,b,c,d in re.findall(r'S1REPLAYPENDING (\d+) (\d+) (\d+) (\d+)',txt)]
   exseq=[(k,k-10,k) for k in range(10,1191,10)]
   exact=[(x['gen'],x['ref_raw'],x['cur_raw']) for x in ev]==exseq
   due=all(x['due']==x['gen']+delay for x in ev)
   closed=len(ev)==len(applied)+len(drops)+len(pending)
   good=len(ev)==119 and len(applied)==119 and not miss and not drops and not pending and exact and due and closed
   okall &= good
   per[e]={'ate':scores[e]['ate_full'],'fuel_peak':scores[e].get('peak_fuel_per_frame'),'fuel_median':scores[e].get('median_fuel_per_frame'),'fuel_p95':scores[e].get('p95_fuel_per_frame'),'generated':len(ev),'generated_events':ev,'generation_misses':miss,'applied':len(applied),'applied_events':applied,'dropped_events':drops,'pending_events':pending,'exact_schedule':exact,'due_frames_exact':due,'accounting_closed':closed,'coverage_valid':good}
  st['arms'][f'delay{delay}']={'score':str(score),'wasm_sha256':sha(wasm),'source_sha256':sha(rp),'compile_flags':(wasm.parent/'flags.txt').read_text().strip(),'ates':{e:scores[e]['ate_full'] for e in eps},'per_episode':per,'all_119_applied_every_episode':okall}; atomic_status(st)
  if not okall:
   st.update(status='invalid_coverage',causal_comparison_valid=False,finished=time.time()); atomic_status(st); return
 # Summary and paired bootstrap by actual scene (aliases are explicitly retained).
 diffs={e:st['arms']['delay4']['ates'][e]-st['arms']['delay0']['ates'][e] for e in eps}
 scene={e:base[e].get('scene','unknown') for e in eps}; groups=sorted(set(scene.values())); rng=np.random.default_rng(20261128); vals=[]
 for _ in range(10000):
  chosen=rng.choice(groups,len(groups),replace=True); sample=[diffs[e] for g in chosen for e in eps if scene[e]==g]; vals.append(float(np.mean(sample)))
 vals=np.asarray(vals); d0=np.array([st['arms']['delay0']['ates'][e] for e in eps]); d4=np.array([st['arms']['delay4']['ates'][e] for e in eps]); bc=np.array([base[e]['ate_full'] for e in eps]); cc=np.array([ctrl[e]['ate_full'] for e in eps])
 st['summary']={'n':24,'mean_ate':{'original_baseline':float(bc.mean()),'fixed5_control':float(cc.mean()),'delay0':float(d0.mean()),'delay4':float(d4.mean())},'median_ate':{'original_baseline':float(np.median(bc)),'fixed5_control':float(np.median(cc)),'delay0':float(np.median(d0)),'delay4':float(np.median(d4))},'worst_ate':{'original_baseline':float(bc.max()),'fixed5_control':float(cc.max()),'delay0':float(d0.max()),'delay4':float(d4.max())},'paired_d4_minus_d0_mean':float(np.mean(list(diffs.values()))),'paired_d4_minus_d0_median':float(np.median(list(diffs.values()))),'paired_bootstrap95_scene_cluster':[float(x) for x in np.percentile(vals,[2.5,97.5])],'actual_scene_alias_caveat':f'{len(groups)} distinct scene labels for 24 episodes; cluster bootstrap uses observed labels, aliases may reduce effective independent scene count','score_failures':{'original_baseline':0,'fixed5_control':0,'delay0':0,'delay4':0},'actual_fuel':{a:{e:{'peak_fuel_per_frame':st['arms'][a]['per_episode'][e]['fuel_peak'],'median_fuel_per_frame':st['arms'][a]['per_episode'][e]['fuel_median'],'p95_fuel_per_frame':st['arms'][a]['per_episode'][e]['fuel_p95']} for e in eps} for a in ('delay0','delay4')}}
 st.update(status='complete',causal_comparison_valid=True,finished=time.time()); atomic_status(st)
 write_results(st)
def write_results(st):
 s=st['summary']; lines=['# Fixed-five matched translation delay validation','',f"Status: `{st['status']}`. Coverage valid: **{st.get('causal_comparison_valid',False)}**.",'',f"24 cached flights, balanced 8 per class; fixed backend `{st['backend']}`. All arms use zero injected noise and assumed EKF sigma 2 mm. The 119 raw endpoint pairs `(k-10,k)` were frozen before delay arms.",'','| Arm | Mean ATE (m) | Median (m) | Worst (m) |','|---|---:|---:|---:|']
 for a in ('original_baseline','fixed5_control','delay0','delay4'):
  v=s['mean_ate'][a]; lines.append(f"| {a} | {v:.6f} | {s['median_ate'][a]:.6f} | {s['worst_ate'][a]:.6f} |")
 lines+=['',f"Paired d4−d0 mean: **{s['paired_d4_minus_d0_mean']:.6f} m**; scene cluster bootstrap 95% interval {s['paired_bootstrap95_scene_cluster']} m.",'',s['actual_scene_alias_caveat'],'','Ground truth is diagnostic and queried only during measurement generation. This is not a deployable model or production result. Actual fuel is recorded in status.json from evaluator outputs where available.']
 p=ROOT/'RESULTS.md'; t=p.with_suffix('.md.tmp'); t.write_text('\n'.join(lines)+'\n'); t.replace(p)
if __name__=='__main__': main()
