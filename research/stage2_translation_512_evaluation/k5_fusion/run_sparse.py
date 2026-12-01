#!/usr/bin/env python3
import sys,json,hashlib,re,os
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; ROOT=H.parents[2]; BASE=H.parent/'artifacts/512'; OUT=H/'artifacts_sparse'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT)); from research.stage2_translation_adapter import fusion_harness as f
from research.single_model.run_variant import run_guest_fast
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
pred=load(BASE/'original24_predictions.json'); ref=load(ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json'); cal=load(BASE/'cal24_predictions.json')
key=lambda r:(r['flight_id'],tuple(r['raw_indices']),r['horizon_frames'])
a={key(r):r for r in pred['rows']}; b={key(r):r for r in ref['rows']}; assert len(a)==len(b)==11448 and a.keys()==b.keys()
assert all(all(v[z]==b[k][z] for z in ('cache_indices','frame_pair','timestamps_s','input_sha256')) for k,v in a.items())
assert sha(pred['checkpoint_path'])==pred['checkpoint_sha256']==cal['checkpoint_sha256']
def join(d,records):
 p={key(r):r for r in d['rows'] if r['horizon_frames']==5}; result={}
 for rec in records:
  eid=rec['id']; seq=[]
  with np.load(rec['path'],allow_pickle=False) as z:
   for j,h in enumerate(z['input_horizon_frames']):
    if int(h)!=5:continue
    raw=(int(z['input_frame_index_a'][j])*5,int(z['input_frame_index_b'][j])*5); r=p[(eid,raw,5)]
    assert r['row_index']==j and r['frame_pair']==list(raw) and raw[1]-raw[0]==5 and np.allclose(r['timestamps_s'],z['input_endpoint_times_s'][j],rtol=0,atol=1e-9)
    seq.append((raw[1],np.array(r['prediction_body_m']),np.array(z['label_gt_body_displacement_m'][j])))
  assert sorted(x[0] for x in seq)==list(range(5,1200,5));result[eid]=sorted(seq,key=lambda x:x[0])
 return result
calj=join(cal,load(BASE/'records/cal24_records.json')); err=np.concatenate([np.stack([p-y for k,p,y in seq]) for seq in calj.values()]); sigma=float(np.sqrt(np.mean(err**2)))
lag=[]
for seq in calj.values():
 e=np.stack([p-y for k,p,y in seq]); lag.extend(zip(e[:-1],e[1:]))
x=np.array([q[0] for q in lag]);y=np.array([q[1] for q in lag]);corr=[float(np.corrcoef(x[:,i],y[:,i])[0,1]) for i in range(3)]
ids=f.selected_ids(); records={r['id']:r for r in load(BASE/'records/original24_records.json')}; orig=join(pred,[records[e] for e in ids.values()]);
summary={'status':'running','scope':'local cached predictions and GT-only oracle; no neural inference fuel, no TEST/server','checkpoint_sha256':pred['checkpoint_sha256'],'pred_sha256':sha(BASE/'original24_predictions.json'),'cal_pred_sha256':sha(BASE/'cal24_predictions.json'),'reference_pred_sha256':sha(ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json'),'exact_pair_input_hash_parity':len(a),'parity_mismatches':0,'cal24':{'flights':len(calj),'pairs':len(err),'isotropic_uncentered_residual_rms_sigma_m':sigma,'bias_pred_minus_gt_m':err.mean(axis=0).tolist(),'adjacent_nonoverlap_residual_component_correlation':corr,'lag_pairs':len(lag)},'predeclared':'clone every 5, max 8; every 10 frame thinned exact K5 factors; same covariance and schedule in model and oracle, no bias correction; no tuning on panel','arms':{}}
status=OUT/'status.json';save=lambda:status.write_text(json.dumps(summary,indent=2)+'\n');save()
baseflags=(f.SEB/'gen3/agents/anchors/builds/snace6e1/flags.txt').read_text().strip(); common=' '.join(x for x in baseflags.split() if not x.startswith(('AN_ACE=','AN_DTH=','AN_CEF=')))+f' AN_ACE=0 CLONE_EVERY=5 MAX_CLONES=8 OR=1 OR_CACHED=1 OR_RT_ON=1 OR_RT_EV=10 OR_RT_SPAN=5 OR_RT_ABS={sigma:.12g} OR_RT_EXACT_AGE=1 OR_NK=0 OR_SCALE=0 OR_VEL_ON=0 OR_GRAV_ON=0 OR_BG_ON=0 OR_BA_ON=0 OR_ROT_ON=0 OR_DZ_ON=0 OR_ALT_ON=0 OR_POS_ON=0'
def header(seq,oracle):
 rows={k:(y if oracle else p) for k,p,y in seq}; s=['static const double cached_prediction[1200][3] = {']
 s += [' {%0.17g,%0.17g,%0.17g},'%tuple(rows.get(k,np.zeros(3))) for k in range(1200)]
 s+=['};','static const unsigned char cached_prediction_valid[1200] = {',' '+','.join('1' if k in rows else '0' for k in range(1200)),'};']; return '\n'.join(s)+'\n'
for cls,eid in ids.items():
 pool=OUT/eid/'pool';pool.mkdir(parents=True,exist_ok=True); link=pool/f'{eid}.zip';link.unlink(missing_ok=True);link.symlink_to((f.KEEP/f'{eid}.zip').resolve())
 for arm in ('same_policy_no_measurement','cached_translation','oracle_translation'):
  hdr=header(orig[eid],arm=='oracle_translation'); wasm=f.build(eid,hdr,arm,common+f' CACHED_ON={int(arm!="same_policy_no_measurement")}',output_root=OUT)
  score=run_guest_fast(wasm,pool,OUT/'runs',workers=1,name=f'{eid}_{arm}'); data=load(score);row=data['rows'][0]; assert len(data['rows'])==1 and row.get('completed') and not row.get('failure') and row.get('ate_full') is not None and not row.get('filled_full',0),row
  logs=list((score.parent/eid/'report/logs').glob('*/stderr.txt'));assert len(logs)==1;log=logs[0].read_text(errors='replace');events=[tuple(map(int,x)) for x in re.findall(r'^RT_EVENT (\d+) (\d+)$',log,re.M)];skips=re.findall(r'^RT_SKIP (\d+) (\d+)$',log,re.M);expected=[(k,k-5) for k in range(10,1200,10)];assert events==expected and not skips,(eid,arm,len(events),skips[:5])
  summary['arms'][f'{eid}/{arm}']={'class':cls,'ate_full_m':row['ate_full'],'pairs':len(events),'skips':len(skips),'event_pair_sha256':hashlib.sha256(json.dumps(events).encode()).hexdigest(),'wasm_sha256':sha(wasm),'score_path':str(score)};save();print(eid,arm,row['ate_full'],flush=True)
summary['status']='complete';save()
