#!/usr/bin/env python3
"""Frozen track geometry evaluator. Adapter must export load(checkpoint), predict(model, gray, K)."""
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent; DEPTH=ROOT/'research/stage2_depth_full'
sys.path.insert(0,str(ROOT/'research/stage3_depth_translation_geometry')); import prototype as g

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def loadmod(path):
 spec=importlib.util.spec_from_file_location('adapter',path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def summary(rows):
 result={}
 for arm in ('oracle_gt','oracle_gyro','matched_oracle_gt','matched_oracle_gyro','matched_learned_gt','matched_learned_gyro','learned_gt','learned_gyro','direct'):
  ok=[w for w in rows if w['arms'].get(arm,{}).get('status')=='ok']; result[arm]={'success':len(ok),'attempted':len(rows),'coverage':len(ok)/len(rows) if rows else 0,'windows':[w['window_id'] for w in ok]}
  for key in ('error_m','direction_deg'):
   v=[w['arms'][arm][key] for w in ok if w['arms'][arm].get(key) is not None];result[arm]['median_'+key]=float(np.median(v)) if v else None
 for rot in ('gt','gyro'):
  for left,right in [('matched_oracle_'+rot,'matched_learned_'+rot),('direct','learned_'+rot)]:
   both=[w for w in rows if all(w['arms'].get(k,{}).get('status')=='ok' for k in (left,right))]
   result['paired_'+left+'_vs_'+right]={'windows':[w['window_id'] for w in both],'count':len(both),'median_error_m':{k:float(np.median([w['arms'][k]['error_m'] for w in both])) if both else None for k in (left,right)},'median_direction_deg':{k:float(np.median([w['arms'][k]['direction_deg'] for w in both])) if both else None for k in (left,right)}}
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['bootstrap','expanded','full'],default='expanded');ap.add_argument('--checkpoint',type=Path);ap.add_argument('--adapter',type=Path,default=OUT/'stage2_adapter.py');ap.add_argument('--wait-full-detached',action='store_true');a=ap.parse_args()
 ck=a.checkpoint or DEPTH/'artifacts'/a.stage/'checkpoint_best.pt'
 if a.wait_full_detached:
  if a.stage!='full' or os.getsid(0)!=os.getpid(): ap.error('waiting requires --stage full and detached session (setsid)')
  status=DEPTH/'artifacts/full/training_status.json'
  while not (ck.exists() and status.exists() and json.loads(status.read_text()).get('status')=='complete'): time.sleep(60)
 if not ck.exists(): raise FileNotFoundError(ck)
 frozen=json.loads((OUT/'frozen_manifest.json').read_text());records=frozen['val'];adapter=loadmod(a.adapter); model,provenance=adapter.load(ck)
 # Require manifest-backed checkpoints to preserve frozen asset disjointness.
 manifest_hash=provenance.get('manifest_sha256');manifest=DEPTH/f'dataset_manifest_{a.stage}.json'
 if manifest_hash:
  if not manifest.exists() or sha(manifest)!=manifest_hash: raise RuntimeError('checkpoint manifest missing or hash mismatch')
  m=json.loads(manifest.read_text()); train={x['asset_key'] for x in m['splits']['train']}; held={x['asset_key'] for x in records}
  if train & held: raise RuntimeError('held-out assets overlap checkpoint training')
  if held!={x['asset_key'] for x in m['splits']['val']}:raise RuntimeError('validation assets differ')
 direct_file=ROOT/'research/stage3_depth_translation_geometry/direct_baseline.json';direct={x['window_id']:x for x in json.loads(direct_file.read_text())['windows']} if direct_file.exists() else {}
 rows=[]
 for rec in records:
  eid=rec['id']; trackfile=OUT/(eid+'.json'); inputs=json.loads(trackfile.read_text());raw=np.load(g.CACHE/(eid+'.npz'));arr=np.load(rec['path']);_,gt,times=g.read_meta(eid);K=arr['K'].astype(float);Ki=np.linalg.inv(K);Rbc=raw['Tbc'][:3,:3];rbc=raw['Tbc'][:3,3]
  if sha(rec['path'])!=rec['sha256']:raise RuntimeError('label hash mismatch '+eid)
  if len(inputs)!=len(arr['cache_frame_indices']):raise RuntimeError('missing track windows '+eid)
  for j,track in enumerate(inputs):
   ci=int(arr['cache_frame_indices'][j]);end=ci+2; wid=f'{eid}:{j}:{ci}->{end}'
   if track['window_id']!=wid:raise RuntimeError('track pair mismatch '+wid)
   p=np.asarray(track['p']).reshape(-1,2);q=np.asarray(track['q']).reshape(-1,2);z=np.asarray(track['depth']);vis=np.asarray(track['visible'],bool);b1=np.c_[p,np.ones(len(p))]@Ki.T;b2=np.c_[q,np.ones(len(q))]@Ki.T
   pred=adapter.predict(model,raw['frames0'][ci],K);dp,validp=g.sample_depth(pred,np.isfinite(pred)&(pred>.1)&(pred<100),p);validp &= np.isfinite(dp)&(dp>.1)&(dp<100);oracle=vis&np.isfinite(z)&(z>.1)&(z<100);matched=oracle&validp
   pos0,R0=g.interp_pose(gt,int(times[ci*5]));pos1,R1=g.interp_pose(gt,int(times[end*5]));Rgt=(R1@Rbc).T@(R0@Rbc);Rg=Rbc.T@(raw['Rcum0'][end].T@raw['Rcum0'][ci])@Rbc;lever=R0.T@R1@rbc-rbc;target=R0.T@(pos1-pos0);t_true=(R1@Rbc).T@((pos0+R0@rbc)-(pos1+R1@rbc));closure=float(np.linalg.norm(Rbc@(-Rgt.T@t_true)-lever-target))
   row={'window_id':wid,'flight_id':eid,'scene':rec['class'],'tracks':len(p),'oracle_visible_in_range':int(oracle.sum()),'learned_valid':int(validp.sum()),'matched_track_indices':np.flatnonzero(matched).tolist(),'oracle_track_indices':np.flatnonzero(oracle).tolist(),'learned_track_indices':np.flatnonzero(validp).tolist(),'lever_arm_change_body_m':lever.tolist(),'gt_body_m':target.tolist(),'sign_extrinsic_closure_m':closure,'arms':{}}
   for name,zz,mask,R in [('oracle_gt',z,oracle,Rgt),('oracle_gyro',z,oracle,Rg),('matched_oracle_gt',z,matched,Rgt),('matched_oracle_gyro',z,matched,Rg),('matched_learned_gt',dp,matched,Rgt),('matched_learned_gyro',dp,matched,Rg),('learned_gt',dp,validp,Rgt),('learned_gyro',dp,validp,Rg)]:
    ids=np.flatnonzero(mask);seed=int.from_bytes(hashlib.sha256((wid+('matched' if name.startswith('matched_') else name)).encode()).digest()[:4],'little');test,diag=g.solve_translation(b1[ids]*zz[ids,None],b2[ids],R,seed)
    if test is not None:
     d=Rbc@(-R.T@test)-lever;den=np.linalg.norm(d)*np.linalg.norm(target);diag.update(error_m=float(np.linalg.norm(d-target)),direction_deg=float(np.degrees(np.arccos(np.clip(d@target/den,-1,1)))) if den>1e-12 else None,displacement=d.tolist())
    row['arms'][name]=diag
   if wid in direct:
    d=np.asarray(direct[wid]['direct_prediction_body_m']);den=np.linalg.norm(d)*np.linalg.norm(target);row['arms']['direct']={'status':'ok','displacement':d.tolist(),'error_m':float(np.linalg.norm(d-target)),'direction_deg':float(np.degrees(np.arccos(np.clip(d@target/den,-1,1)))) if den>1e-12 else None}
   rows.append(row)
 result={'status':'complete','stage':a.stage,'checkpoint':str(ck.resolve()),'checkpoint_sha256':sha(ck),'checkpoint_provenance':provenance,'adapter_sha256':sha(a.adapter),'frozen_manifest_sha256':sha(OUT/'frozen_manifest.json'),'source_manifest_sha256':frozen['source_sha256'],'track_sha256':{r['id']:sha(OUT/(r['id']+'.json')) for r in records},'direct_source_sha256':sha(direct_file) if direct_file.exists() else None,'evaluator_sha256':sha(__file__),'test745_opened':False,'max_extrinsic_closure_m':max(r['sign_extrinsic_closure_m'] for r in rows),'summary':summary(rows),'by_scene':{s:summary([r for r in rows if r['scene']==s]) for s in sorted({r['scene'] for r in rows})},'windows':rows}
 out=OUT/f'results_{a.stage}.json';out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'output':str(out),'windows':len(rows),'max_extrinsic_closure_m':result['max_extrinsic_closure_m'],'summary':result['summary']},indent=2))
if __name__=='__main__':main()
