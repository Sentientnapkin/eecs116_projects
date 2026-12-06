#!/usr/bin/env python3
import json,re,csv,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; B=H.parent/'high_accuracy_oracle_bundle'; manifest=json.loads((H/'manifest.json').read_text()); pairs=[]; flights=[]
def ang(R):
 t=np.arccos(np.clip((np.trace(R)-1)/2,-1,1)); v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
 assert t < 3.0
 return v/2 if t<1e-8 else v*(t/(2*np.sin(t)))
def corr(a,b): return float(np.corrcoef(a,b)[0,1])
def rank(a): return np.argsort(np.argsort(a))
def decomp(E,g):
 v=ang(E); y=v@g;return np.linalg.norm(v),np.linalg.norm(v-y*g),abs(y)
def rms(x):return np.sqrt(np.mean(np.square(x)))
def getscore(co,ep):
 d=json.loads((B/'runs'/co/'translation/scores.json').read_text());return next(x['ate_full'] for x in d['rows'] if x['episode']==ep)
for co,ep in manifest['episodes']:
 folder=H/'runs'/co/ep; logs=list((folder/'report/logs').glob('*/stderr.txt'));assert len(logs)==1
 lines=[x for x in logs[0].read_text().splitlines() if x.startswith('AUD ')]; assert len(lines)==119,(ep,len(lines)); local=[]
 for line in lines:
  x=line.split(); k,kc=int(x[1]),int(x[2]);t=float(x[3]);assert kc==k-10 and k%10==0
  a=np.array(list(map(float,x[4:]))); assert len(a)==48
  gt0,gt1,cl,cur,gyro=[a[i:i+9].reshape(3,3) for i in range(0,45,9)]
  for M in (gt0,gt1,cl,cur,gyro): assert np.linalg.norm(M.T@M-np.eye(3))<2e-5
  z=np.array([0,0,1.]);gtpair=gt0.T@gt1;estpair=cl.T@cur;g=gt1.T@z
  f=decomp(gtpair.T@estpair,g);w=decomp(gtpair.T@gyro,g)
  # Gravity error is gauge-invariant; yaw is world-z twist of estimated versus truth rotation.
  tilt=np.arccos(np.clip((gt1.T@z)@(cur.T@z),-1,1));E=cur@gt1.T; yaw=np.arctan2(E[1,0]-E[0,1],E[0,0]+E[1,1])
  d={'cohort':co,'episode':ep,'k':k,'k_ref':kc,'time_s':t,'clone_total_deg':np.degrees(f[0]),'clone_tilt_deg':np.degrees(f[1]),'clone_yaw_deg':np.degrees(f[2]),'gyro_total_deg':np.degrees(w[0]),'gyro_tilt_deg':np.degrees(w[1]),'gyro_yaw_deg':np.degrees(w[2]),'gravity_deg':np.degrees(tilt),'world_yaw_deg':np.degrees(yaw),'bg_x':a[45],'bg_y':a[46],'bg_z':a[47]}
  for name,M in [('gt',gtpair),('clone',estpair),('gyro',gyro),('gt_abs',gt1),('current',cur)]:
   for j,v in enumerate(M.flat):d[f'{name}_R{j}']=v
  local.append(d);pairs.append(d)
 original=getscore(co,ep)
 # evaluate through score_one independently and verify no change from instrumentation
 import sys
 sys.path.insert(0,str(B));import run as bundle
 archive=Path('/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/strong/pools')/co/(ep+'.zip')
 row=bundle.w.score_one(archive,folder); diff=row['ate_full']-original
 assert abs(diff)<1e-10,(ep,diff)
 flights.append({'episode':ep,'cohort':co,'ate_m':original,**{key+'_rms':float(rms([p[key] for p in local])) for key in ('clone_total_deg','clone_tilt_deg','clone_yaw_deg','gyro_total_deg','gyro_tilt_deg','gyro_yaw_deg','gravity_deg','world_yaw_deg')}})
with (H/'pairs.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)
with (H/'flights.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=flights[0].keys());w.writeheader();w.writerows(flights)
keys=[k for k in flights[0] if k.endswith('_rms')]; summary={k:{'mean_flight_rms_deg':float(np.mean([f[k] for f in flights])),'pearson_with_ate':corr([f[k] for f in flights],[f['ate_m'] for f in flights]),'spearman_with_ate':corr(rank([f[k] for f in flights]),rank([f['ate_m'] for f in flights]))} for k in keys}
(H/'summary.json').write_text(json.dumps({'n_flights':len(flights),'n_pairs':len(pairs),'flights':flights,'summary':summary},indent=2)+'\n');print(json.dumps(summary,indent=2))
