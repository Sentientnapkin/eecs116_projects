#!/usr/bin/env python3
"""Offline target join, standalone original24 scoring, and separate CAL24 fits."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def correlate(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float)
 return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and x.std()>0 and y.std()>0 else None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--split',required=True);ap.add_argument('--predictions',required=True);ap.add_argument('--records',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
 pred=json.loads(Path(a.predictions).read_text()); records=json.loads(Path(a.records).read_text()); byrec={str(r['id']):r for r in records}
 if pred['flight_ids']!=sorted(byrec): raise RuntimeError('predictions and target record selection differ')
 bypred={(r['flight_id'],tuple(r['raw_indices']),int(r['horizon_frames'])):r for r in pred['rows']}
 allpred=dict(bypred)
 results={}; joined={}
 for horizon in (5,10):
  all_p=[];all_y=[];all_e=[];flight_stats={};seqs=[]
  for eid,rec in byrec.items():
   with np.load(rec['path'],allow_pickle=False) as z:
    ia=z['input_frame_index_a'];ib=z['input_frame_index_b'];hs=z['input_horizon_frames'];gt=z['label_gt_body_displacement_m'];ts=z['input_endpoint_times_s']
    P=[];Y=[];ends=[]
    for j,h in enumerate(hs):
     if int(h)!=horizon:continue
     raw=(int(ia[j])*5,int(ib[j])*5);key=(eid,raw,horizon)
     if key not in bypred:raise RuntimeError(f'missing exact prediction {key}')
     r=bypred.pop(key)
     if r['row_index']!=j or r['frame_pair']!=list(raw) or raw[1]-raw[0]!=horizon or not np.allclose(r['timestamps_s'],ts[j],rtol=0,atol=1e-9):raise RuntimeError(f'frame/timestamp/label row mismatch {key}')
     P.append(r['prediction_body_m']);Y.append(gt[j]);ends.append(raw[1])
   P=np.asarray(P,float);Y=np.asarray(Y,float);E=P-Y;N=np.linalg.norm(E,axis=1)
   if len(P)!=(239 if horizon==5 else 238):raise RuntimeError(f'{eid} K{horizon} coverage {len(P)}')
   all_p.extend(P);all_y.extend(Y);all_e.extend(E);seqs.append((np.array(ends),E))
   flight_stats[eid]={'pairs':len(P),'mean_error_norm_m':float(N.mean()),'median_error_norm_m':float(np.median(N)),'axis_bias_pred_minus_gt_m':E.mean(0).tolist(),'axis_mae_m':np.abs(E).mean(0).tolist(),'axis_rmse_m':np.sqrt((E**2).mean(0)).tolist()}
  P=np.asarray(all_p);Y=np.asarray(all_y);E=np.asarray(all_e);N=np.linalg.norm(E,axis=1)
  c=[];adj=[];non=[]
  for ends,e in seqs:
   order=np.argsort(ends);ends=ends[order];e=e[order]
   for i in range(1,len(e)):
    if ends[i]-ends[i-1]==5:adj.append((e[i-1],e[i]))
   index={int(k):v for k,v in zip(ends,e)}
   for k in sorted(index):
    if k+10 in index: non.append((index[k],index[k+10]))
  def lag(pairs):
   if not pairs:return {'pair_count':0,'component_corr':[None]*3,'norm_corr':None}
   X=np.stack([x for x,y in pairs]);Z=np.stack([y for x,y in pairs]);return {'pair_count':len(X),'component_corr':[correlate(X[:,i],Z[:,i]) for i in range(3)],'norm_corr':correlate(np.linalg.norm(X,axis=1),np.linalg.norm(Z,axis=1))}
  results[f'K{horizon}']={'pair_count':len(E),'flight_count':len(flight_stats),'pooled_mean_error_norm_m':float(N.mean()),'pooled_median_error_norm_m':float(np.median(N)),'pooled_p90_error_norm_m':float(np.quantile(N,.9)),'flight_weighted_mean_error_norm_m':float(np.mean([v['mean_error_norm_m'] for v in flight_stats.values()])),'pooled_axis_bias_pred_minus_gt_m':E.mean(0).tolist(),'pooled_axis_mae_m':np.abs(E).mean(0).tolist(),'pooled_axis_rmse_m':np.sqrt((E**2).mean(0)).tolist(),'pooled_residual_covariance_m2':np.cov(E.T,ddof=1).tolist(),'pooled_residual_correlation':np.corrcoef(E.T).tolist(),'adjacent_overlapping_window_residual_lag':lag(adj),'adjacent_nonoverlap_event_residual_lag':lag(non),'per_flight':flight_stats}
  if horizon==10: joined={'prediction':P,'truth':Y,'residual':E}
 if bypred:raise RuntimeError(f'unmatched predictions {len(bypred)}')
 outdir=Path(a.out);outdir.parent.mkdir(parents=True,exist_ok=True)
 if a.split=='original24':
  report={'schema':'stage2-scaling-original24-metrics-v1','model':a.model,'split':'original frozen validation 24','checkpoint_sha256':pred['checkpoint_sha256'],'prediction_sha256':hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest(),'targets_opened_after_predictions':True,'calibration_fit_ids':[],'metrics':results}
  p=outdir/'original24_metrics.json'
 else:
  cal=joined['residual']; truth=joined['truth']; predv=joined['prediction']; byflight={}
  for eid in byrec:
   r=[]
   for x in pred['rows']:
    if x['flight_id']==eid and x['horizon_frames']==10:
     # Labels have already been joined above; pair-index via exact key for a per-flight fit.
     r.append(x)
   ix=[i for i,x in enumerate(pred['rows']) if x['flight_id']==eid and int(x['horizon_frames'])==10]
   # joined order is records iteration with per-flight rows, preserve target builder's per-flight order.
   byflight[eid]=None
  # Re-join K10 by flight after coverage verification to avoid a row-order ambiguity.
  group=[]
  for eid,rec in byrec.items():
   with np.load(rec['path'],allow_pickle=False) as z:
    g=[];ps=[]
    for j,h in enumerate(z['input_horizon_frames']):
     if int(h)!=10:continue
     key=(eid,(int(z['input_frame_index_a'][j])*5,int(z['input_frame_index_b'][j])*5),10)
     # Use immutable prediction lookup; labels remain in this offline calibration phase.
     rr=allpred.get(key)
     if rr is None: raise RuntimeError(f'missing exact CAL24 prediction {key}')
     ps.append(rr['prediction_body_m']);g.append(z['label_gt_body_displacement_m'][j])
    E=np.asarray(ps)-np.asarray(g);group.append(E);byflight[eid]={'pairs':len(E),'residual_mean_m':E.mean(0).tolist(),'residual_covariance_m2':np.cov(E.T,ddof=1).tolist()}
  R=np.concatenate(group); C=np.cov(R.T,ddof=1); bias=R.mean(0)
  calreport={'schema':'stage2-scaling-cal24-calibration-v1','model':a.model,'split':'frozen CAL24; disjoint from original24','checkpoint_sha256':pred['checkpoint_sha256'],'prediction_sha256':hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest(),'fit_horizon_frames':10,'flight_count':len(byflight),'pair_count':len(R),'pooled_residual_bias_pred_minus_gt_m':bias.tolist(),'equal_flight_residual_bias_m':np.mean([np.asarray(v['residual_mean_m']) for v in byflight.values()],axis=0).tolist(),'centered_residual_covariance_m2':C.tolist(),'residual_axis_std_m':np.sqrt(np.diag(C)).tolist(),'residual_axis_correlation':np.corrcoef(R.T).tolist(),'per_flight':byflight,'fit_use':'CAL24 only; do not fit/retune on original24; no correction applied to fixed-sigma fusion arm'}
  p=outdir/'cal24_calibration.json';p.write_text(json.dumps(calreport,indent=2,allow_nan=False)+'\n');return
 p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'model':a.model,'split':a.split,'metrics_path':str(p),'horizons':{k:v['flight_weighted_mean_error_norm_m'] for k,v in results.items()}},indent=2))
if __name__=='__main__':main()
