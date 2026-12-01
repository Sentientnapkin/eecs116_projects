#!/usr/bin/env python3
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import run
base=run.BASE;p=json.loads((base/'cal24_predictions.json').read_text()); rec=json.loads((base/'records/cal24_records.json').read_text());lk={(r['flight_id'],tuple(r['raw_indices'])):r for r in p['rows'] if r['horizon_frames']==10};seq=[]
for f in rec:
 e=[]
 with np.load(f['path'],allow_pickle=False) as z:
  for j,h in enumerate(z['input_horizon_frames']):
   a=int(z['input_frame_index_a'][j])*5;b=int(z['input_frame_index_b'][j])*5
   if int(h)==10 and b%10==0:e.append(np.array(lk[(f['id'],(a,b))]['prediction_body_m'])-z['label_gt_body_displacement_m'][j])
 seq.append(e)
x=np.array(seq); mu=x.mean((0,1));r=x-mu;rho=run.fit()['rho'];w=r[:,1:]-rho*r[:,:-1]
def corr(a,b):return [float(np.corrcoef(a[:,:,i].ravel(),b[:,:,i].ravel())[0,1]) for i in range(3)]
out={'lag_event_axis_correlations':{str(k):corr(r[:,:-k],r[:,k:]) for k in [1,2,4,8]},'whitened_lag1_axis_correlations':corr(w[:,:-1],w[:,1:]),'per_flight_residual_mean_std_m':x.mean(1).std(0).tolist(),'pooled_residual_std_m':r.std((0,1)).tolist()}
(HERE/'cal_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
