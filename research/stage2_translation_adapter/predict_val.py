#!/usr/bin/env python3
"""Frozen 24-flight VAL causal prediction export (never reads target arrays)."""
import argparse, hashlib, json, sys, io
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
FULL=ROOT/'research/stage2_translation_full'
sys.path.insert(0,str(FULL)); sys.path.insert(0,str(HERE))
import adapter

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--data-root',default=str(ROOT/'research/stage2_translation_intermediate')); ap.add_argument('--manifest',default=None); ap.add_argument('--out',default=str(HERE/'artifacts/val_predictions.json')); ap.add_argument('--batch-size',type=int,default=32); ap.add_argument('--expected-checkpoint-sha256',default=None); args=ap.parse_args()
 import torch
 from training import read_manifest
 from training_model import build_model
 data=Path(args.data_root); manifest=Path(args.manifest) if args.manifest else data/'data_manifest.json'
 m,_,records=read_manifest(data,'val',manifest)
 fixed=json.loads((ROOT/'research/stage2_translation_pilot/fixed_manifest.json').read_text())
 expected={str(r['id']) for r in fixed['val']}; actual={str(r['id']) for r in records}
 if len(expected)!=24 or actual!=expected: raise RuntimeError(f'frozen VAL mismatch expected={len(expected)} actual={len(actual)} missing={sorted(expected-actual)[:3]}')
 ckpath=Path(args.checkpoint); blob=ckpath.read_bytes(); ckhash=hashlib.sha256(blob).hexdigest()
 if args.expected_checkpoint_sha256 and ckhash!=args.expected_checkpoint_sha256: raise RuntimeError('checkpoint hash differs from completed trainer receipt')
 ck=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False); norm=ck['normalization']
 model=build_model(torch); model.load_state_dict(ck.get('model',ck.get('model_state_dict'))); model.eval()
 rows=[]; skips=[]
 for rec in records:
  # Load only causal inputs by key; label/pose arrays are never decompressed or read.
  allowed=('images0','input_frame_index_a','input_frame_index_b','input_endpoint_times_s','input_horizon_frames','input_duration_s','input_imu_summary_mean_std','input_gyro_prefix_rotation_body','calibration_K_128','calibration_T_body_camera')
  with np.load(rec['path'],allow_pickle=False) as z: a={k:z[k].copy() for k in allowed}
  pairs=[]
  for j in range(len(a['input_horizon_frames'])):
   try: pairs.append((j,adapter.causal_pair_inputs(a,j)))
   except ValueError as e:
    if 'exact raw endpoint stride mismatch' in str(e):
     skips.append({'flight_id':rec['id'],'row_index':j,'cache_indices':[int(a['input_frame_index_a'][j]),int(a['input_frame_index_b'][j])],'horizon_frames':int(a['input_horizon_frames'][j]),'reason':'exact_endpoint_stride_mismatch'})
     continue
    raise
  for lo in range(0,len(pairs),args.batch_size):
   batch=pairs[lo:lo+args.batch_size]; xx,aux=adapter.make_input_batch(torch,[p for _,p in batch],norm,'cpu')
   with torch.inference_mode(): y=model(xx,aux).cpu().numpy()*norm['label_std']+norm['label_mean']
   for (j,p),pred in zip(batch,y):
    rows.append({'flight_id':rec['id'],'cache_indices':p['cache_indices'],'raw_indices':p['raw_indices'],'frame_pair':p['frame_pair'],
      'horizon_frames':p['horizon_frames'],'timestamps_s':p['timestamps_s'],'input_sha256':adapter.row_hash(p),
      'prediction_body_m':pred.tolist(),'covariance_body_m2':(np.eye(3)*.35**2).tolist(),
      'covariance_status':'uncalibrated_initial_heuristic'})
  print(f'{rec["id"]}: emitted {len(pairs)} exact pairs',flush=True)
 out={'schema':'causal-finite-relative-translation-v1','split':'frozen-24-VAL','flight_ids':sorted(actual),
      'checkpoint_sha256':ckhash,'checkpoint_path':str(ckpath.resolve()),'skipped_rows':skips,'input_contract':'causal images, calibration, IMU prefix/summary, exact endpoint timestamps; target and pose arrays excluded',
      'covariance_note':'isotropic 0.35m sigma heuristic; not calibrated','row_count':len(rows),'rows':rows}
 Path(args.out).parent.mkdir(parents=True,exist_ok=True); Path(args.out).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(f'wrote {len(rows)} exact causal predictions; skipped {len(skips)} nonmatching rows to {args.out}',flush=True)
if __name__=='__main__': main()
