#!/usr/bin/env python3
"""Target-only residual audit for the three flights used by the local fusion diagnostic."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
PRED=HERE/'artifacts/val_predictions.json'; FUS=HERE/'artifacts/fusion_status.json'

def corr(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float)
 return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else None

def main():
 d=json.loads(PRED.read_text()); f=json.loads(FUS.read_text()); ids=sorted({k.split('/')[0] for k in f['arms'] if isinstance(f['arms'][k],dict) and k.endswith('/cached_translation')})
 pmap={}
 for r in d['rows']:
  if r['flight_id'] in ids and int(r['horizon_frames'])==10:
   key=(r['flight_id'],tuple(r['raw_indices']),10)
   if key in pmap: raise RuntimeError(f'duplicate model prediction key {key}')
   pmap[key]=r
 flights={}
 total=0
 for eid in ids:
  path=ROOT/'research/stage2_translation_intermediate/data/val'/f'{eid}.npz'
  with np.load(path,allow_pickle=False) as z:
   hs=z['input_horizon_frames']; ia=z['input_frame_index_a']; ib=z['input_frame_index_b']; y=z['label_gt_body_displacement_m']; t=z['input_endpoint_times_s']
   selected=[]
   for j,h in enumerate(hs):
    if int(h)!=10: continue
    raw=(int(ia[j])*5,int(ib[j])*5); key=(eid,raw,10)
    if key not in pmap: raise RuntimeError(f'missing model exact K10 pair {key}')
    r=pmap.pop(key)
    if (raw[1]-raw[0])!=10 or r['frame_pair']!=list(raw): raise RuntimeError(f'frame mapping mismatch {key}')
    if not np.allclose(r['timestamps_s'],t[j],rtol=0,atol=1e-9): raise RuntimeError(f'timestamp mismatch {key}')
    selected.append((raw[1],np.asarray(r['prediction_body_m'],float),np.asarray(y[j],float)))
  selected.sort(key=lambda q:q[0]); P=np.stack([q[1] for q in selected]); Y=np.stack([q[2] for q in selected]); E=P-Y
  pn=np.linalg.norm(P,axis=1); yn=np.linalg.norm(Y,axis=1); en=np.linalg.norm(E,axis=1)
  denom=pn*yn; mask=denom>1e-10; cosine=np.sum(P*Y,axis=1)[mask]/denom[mask]; angles=np.degrees(np.arccos(np.clip(cosine,-1,1)))
  mag_bias=pn-yn
  lags={}
  for name,a in [('residual_norm',en),('magnitude_error',mag_bias)]: lags[name]=corr(a[:-1],a[1:])
  lags['axis_residual']= [corr(E[:-1,k],E[1:,k]) for k in range(3)]
  flights[eid]={'pair_count':len(P),'exact_pairs_verified':True,'frame':'older body frame; canonical target R_world_body(t0).T @ (p1-p0)',
   'prediction_axis_mean_m':P.mean(0).tolist(),'truth_axis_mean_m':Y.mean(0).tolist(),'residual_bias_pred_minus_truth_axis_m':E.mean(0).tolist(),
   'axis_mae_m':np.abs(E).mean(0).tolist(),'axis_rmse_m':np.sqrt((E**2).mean(0)).tolist(),
   'prediction_magnitude_mean_m':float(pn.mean()),'truth_magnitude_mean_m':float(yn.mean()),'magnitude_bias_mean_m':float(mag_bias.mean()),
   'magnitude_abs_error_mean_m':float(np.abs(mag_bias).mean()),'vector_error_norm_mean_m':float(en.mean()),'vector_error_norm_median_m':float(np.median(en)),
   'direction_angle_deg_mean':float(angles.mean()),'direction_angle_deg_median':float(np.median(angles)),
   'same_direction_fraction':float(np.mean(cosine>0)),'temporal_adjacent_k10_residual_correlation':lags}
  total+=len(P)
 if pmap: raise RuntimeError(f'unmatched extra model pairs: {len(pmap)}')
 if any(x['pair_count']!=238 for x in flights.values()): raise RuntimeError('each selected flight must have exactly 238 K10 rows')
 out={'status':'complete','scope':'descriptive target-only evaluation on same three frozen VAL flights used by cached-prediction local fusion; no fitting/correction','checkpoint_sha256':d['checkpoint_sha256'],'prediction_artifact_sha256':__import__('hashlib').sha256(PRED.read_bytes()).hexdigest(),'flight_ids':ids,'pair_count_total':total,'definition':'prediction minus label_gt_body_displacement_m; both in older body frame','per_flight':flights}
 p=HERE/'artifacts/prediction_residual_audit.json';p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'status':out['status'],'pair_count_total':total,'per_flight':{k:{'residual_bias_pred_minus_truth_axis_m':v['residual_bias_pred_minus_truth_axis_m'],'magnitude_bias_mean_m':v['magnitude_bias_mean_m'],'direction_angle_deg_mean':v['direction_angle_deg_mean'],'temporal_adjacent_k10_residual_correlation':v['temporal_adjacent_k10_residual_correlation']} for k,v in flights.items()}},indent=2))
if __name__=='__main__':main()
