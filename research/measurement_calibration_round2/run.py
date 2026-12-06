#!/usr/bin/env python3
"""Label-blind CAL24 inference, then offline residual calibration/evaluation."""
import sys,json,hashlib,io
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'research/measurement_calibration_round2'
sys.path.insert(0,str(ROOT/'research/stage2_translation_adapter')); sys.path.insert(0,str(ROOT/'research/stage2_translation_full'))
import adapter

def main():
 import torch
 from training_model import build_model
 ckpath=ROOT/'research/stage2_translation_intermediate/artifacts/checkpoint_best.pt'
 if not ckpath.exists(): ckpath=ROOT/'research/stage2_translation_intermediate/checkpoint_best.pt'
 blob=ckpath.read_bytes(); ckhash=hashlib.sha256(blob).hexdigest(); ck=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
 model=build_model(torch); model.load_state_dict(ck.get('model',ck.get('model_state_dict'))); model.eval(); norm=ck['normalization']
 manifest=json.loads((OUT/'cal24_manifest.json').read_text()); outrows=[]
 allowed=('images0','input_frame_index_a','input_frame_index_b','input_endpoint_times_s','input_horizon_frames','input_duration_s','input_imu_summary_mean_std','input_gyro_prefix_rotation_body','calibration_K_128','calibration_T_body_camera')
 # Explicitly load allowed inputs only; labels are not read in this phase.
 for rec in manifest['cal24']:
  with np.load(OUT/'data'/f'{rec["id"]}.npz',allow_pickle=False) as z: a={k:z[k].copy() for k in allowed}
  pairs=[]
  for j in range(len(a['input_horizon_frames'])):
   try: pairs.append((j,adapter.causal_pair_inputs(a,j)))
   except ValueError as e:
    if 'exact raw endpoint stride mismatch' not in str(e): raise
  for lo in range(0,len(pairs),32):
   chunk=pairs[lo:lo+32]; xx,aux=adapter.make_input_batch(torch,[p for _,p in chunk],norm,'cpu')
   with torch.inference_mode(): pred=model(xx,aux).cpu().numpy()*norm['label_std']+norm['label_mean']
   for (j,p),y in zip(chunk,pred): outrows.append({'flight_id':rec['id'],'setting_class':rec['setting_class'],'row':j,'frame_pair':p['frame_pair'],'horizon_frames':p['horizon_frames'],'timestamps_s':p['timestamps_s'],'input_sha256':adapter.row_hash(p),'prediction_body_m':y.tolist()})
  print(f'predicted {rec["id"]}',flush=True)
 predfile={'schema':'label-blind-cal24-predictions-v1','checkpoint_sha256':ckhash,'input_contract':'only causal images, calibration and measured gyro prefix/IMU summary/timestamps','rows':outrows}
 (OUT/'cal24_predictions.json').write_text(json.dumps(predfile,indent=2,allow_nan=False)+'\n')
 # Offline targets are opened only after immutable label-blind predictions are saved.
 targs={}
 for rec in manifest['cal24']:
  with np.load(OUT/'data'/f'{rec["id"]}.npz',allow_pickle=False) as z:
   targs[rec['id']]={'gt':z['label_gt_body_displacement_m'].copy(),'h':z['input_horizon_frames'].copy()}
 def join(rows):
  ps=[]; gs=[]; ids=[]; hs=[]; frames=[]
  for r in rows:
   d=targs.get(r['flight_id'])
   if d is None: continue
   j=int(r['row']); ps.append(r['prediction_body_m']); gs.append(d['gt'][j]);ids.append(r['flight_id']);hs.append(int(r['horizon_frames']));frames.append(r['frame_pair'])
  return np.array(ps),np.array(gs),np.array(ids),np.array(hs),frames
 P,G,I,H,F=join(outrows); R=P-G
 use=H==10; bias=R[use].mean(0); C=np.cov(R[use].T,ddof=1); C+=np.eye(3)*1e-8
 # raw TRAIN residual estimates from checkpoint normalization are not reconstructed here; report model target mean prior vs CAL empirical.
 # original 24 model VAL predictions already have label-blind predictions; targets in their local shard are opened offline now.
 original=json.loads((ROOT/'research/stage2_translation_adapter/artifacts/val_predictions.json').read_text())
 valmanifest=json.loads((ROOT/'research/stage2_translation_pilot/fixed_manifest.json').read_text())['val']; origset={r['id'] for r in valmanifest}
 if origset & {r['id'] for r in manifest['cal24']}: raise RuntimeError('CAL24 overlaps frozen original VAL')
 # Open original eval labels only to score fixed predictions; no fitting on them.
 origrows=[]
 for r in original['rows']:
  if r['flight_id'] not in origset: continue
  origrows.append(r)
 # old frozen shards contain GT label data
 t0={}
 for rec in valmanifest:
  with np.load(ROOT/'research/stage2_translation_intermediate/data/val'/f'{rec["id"]}.npz',allow_pickle=False) as z:t0[rec['id']]=z['label_gt_body_displacement_m'].copy()
 def eval_rows(rows, debias):
  errs=[]; abscomp=[]; ids=[]; hs=[]; starts=[]
  for r in rows:
   if int(r['horizon_frames'])!=10: continue
   j=int(r.get('row_index',r.get('row',-1)))
   # original prediction rows do not carry row index; resolve by exact pair via frame indices
   if j<0:
    # cache index fields correspond to row endpoint indices divided by 5
    j=int(r['cache_indices'][0])
    # Pair vectors may skip non-exact rows; derive label row by matching frame pair.
    recid=r['flight_id'];
    with np.load(ROOT/'research/stage2_translation_intermediate/data/val'/f'{recid}.npz',allow_pickle=False) as z:
     inds=np.where((z['input_frame_index_a']==r['cache_indices'][0])&(z['input_frame_index_b']==r['cache_indices'][1])&(z['input_horizon_frames']==10))[0]
    if not len(inds): continue
    j=int(inds[0])
   e=np.asarray(r['prediction_body_m'])-t0[r['flight_id']][j]-(debias if debias is not None else 0)
   errs.append(e);ids.append(r['flight_id']); hs.append(10);starts.append(int(r['cache_indices'][0]))
  E=np.asarray(errs)
  return {'pairs':len(E),'mean_vector_error_m':E.mean(0).tolist(),'mean_endpoint_error_m':float(np.linalg.norm(E,axis=1).mean()),'median_endpoint_error_m':float(np.median(np.linalg.norm(E,axis=1))),'rmse_vector_m':float(np.sqrt((E*E).sum(1).mean()))}
 # report CAL K10 stats incl selection-aligned event correlations, per-flight weighting
 residuals=R[use]; calib={'flight_count':len(manifest['cal24']),'rows_all_exact':len(P),'k10_rows':int(use.sum()),'k10_equal_flight_bias_m':np.mean([residuals[(I[use]==fid)].mean(0) for fid in set(I[use])],axis=0).tolist(),'k10_pooled_bias_m':bias.tolist(),'k10_covariance_m2':C.tolist(),'k10_std_axes_m':np.sqrt(np.diag(C)).tolist(),'k10_residual_correlation':np.corrcoef(residuals.T).tolist()}
 # Temporal residual corr for same-flight non-overlapping K10 starts at 0,10,...; means for adjacent event residuals.
 lag_pairs=[]
 for fid in set(I):
  inds=np.where((I==fid)&(H==10))[0]; inds=sorted(inds,key=lambda i:F[i][0]); by={F[i][0]:R[i] for i in inds}
  for a in sorted(by):
   if a+10 in by: lag_pairs.append((by[a],by[a+10]))
 if lag_pairs:
  A=np.stack([x for x,y in lag_pairs]);B=np.stack([y for x,y in lag_pairs]); calib['nonoverlap_k10_adjacent_pairs']=len(A);calib['nonoverlap_k10_adjacent_component_corr']=[float(np.corrcoef(A[:,k],B[:,k])[0,1]) for k in range(3)]
 # observed predicted-speed proxy available from predicted vector norm; no GT class/inference labels.
 speed=np.linalg.norm(P[use],axis=1); residual_norm=np.linalg.norm(residuals,axis=1); bins=np.quantile(speed,[0,.33,.67,1]); calib['predicted_speed_bins']=[]
 for i in range(3):
  mask=(speed>=bins[i]) & (speed<=(bins[i+1] if i==2 else np.nextafter(bins[i+1],-np.inf)))
  calib['predicted_speed_bins'].append({'lo_m':float(bins[i]),'hi_m':float(bins[i+1]),'n':int(mask.sum()),'mean_error_m':float(residual_norm[mask].mean()) if mask.any() else None})
 results={'schema':'measurement-calibration-round2-results-v1','checkpoint_sha256':ckhash,'cal24':calib,'cal24_fit_is_not_holdout':True,'original24_fixed_eval':{'raw':eval_rows(origrows,None),'debias_by_cal24_k10_pooled_vector':eval_rows(origrows,bias),'covariance_only':{'note':'same point predictions; covariance metadata alone cannot change endpoint errors without an audited downstream fusion intervention','covariance_m2':C.tolist()}},'formula':'residual = prediction_body_m - label_gt_body_displacement_m; calibrated prediction = prediction - CAL24 K10 pooled residual mean; full covariance estimates centered K10 residuals','limitations':['CAL24 is one independent VAL flight sample per row cluster; calibration fit is descriptive, not holdout performance','non-overlapping K10 temporal correlation is pairwise adjacent events only','no fusion intervention run pending backend audit']}
 (OUT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
