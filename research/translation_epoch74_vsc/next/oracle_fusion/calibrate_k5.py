#!/usr/bin/env python3
"""Descriptive CAL24-only K5 residual calibration; no VAL fitting."""
import json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[3];p=R/'research/translation_epoch74_vsc/evaluation/cal24_predictions.json';d=json.loads(p.read_text());recs={r['id']:r for r in json.loads((R/'research/stage2_translation_512_evaluation/artifacts/512/records/cal24_records.json').read_text())};e=[]
for f in d['flight_ids']:
 z=np.load(recs[f]['path']);lut={(int(x),int(y)):i for i,(x,y) in enumerate(zip(z['input_frame_index_a'],z['input_frame_index_b']))}
 for r in d['rows']:
  if r['flight_id']==f and r['horizon_frames']==5:e.append(np.array(r['prediction_body_m'])-z['label_gt_body_displacement_m'][lut[tuple(r['cache_indices'])]])
e=np.array(e);out={'split':d['split'],'prediction_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'n':len(e),'bias_m':e.mean(0).tolist(),'covariance_m2':np.cov(e,rowvar=False).tolist(),'axis_rmse_m':np.sqrt(np.mean(e**2,axis=0)).tolist(),'mean_norm_m':float(np.linalg.norm(e,axis=1).mean())};(H/'cal24_k5.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
