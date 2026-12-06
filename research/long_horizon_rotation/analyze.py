#!/usr/bin/env python3
import csv,json
from pathlib import Path
import cv2,numpy as np
from collections import Counter
H=Path(__file__).resolve().parent
rows=list(csv.DictReader((H/'pairs.csv').open()))
audit=list(csv.DictReader((H.parent/'orientation_measurement_audit/pairs.csv').open()))
def mat(r,name):return np.array([float(r[f'{name}_R{i}']) for i in range(9)]).reshape(3,3)
def exp(v):return cv2.Rodrigues(v)[0]
def log(M):return cv2.Rodrigues(M)[0].ravel()
def rms(a):return float(np.sqrt(np.mean(np.square(a)))) if len(a) else None
# The correction rate is learned only after each 1s measurement arrives. It corrects
# the next interval; clipped to 0.5 deg/s/component and exponentially smoothed.
for ep in sorted({r['episode'] for r in rows}):
 a={int(r['k']):r for r in audit if r['episode']==ep}
 local=[r for r in rows if r['episode']==ep]
 one={int(r['end']):r for r in local if int(r['seconds'])==1}
 correction=np.zeros(3);inc={}; used=0
 for end in sorted(one):
  r=one[end];G=mat(r,'gyro');inc[end]=G@exp(correction)
  if r['status']=='ok' and int(r['inliers'])>=30 and float(r['gyro_visual_deg'])<5:
   measurement=log(G.T@mat(r,'visual'))
   measurement=np.clip(measurement,-np.deg2rad(.5),np.deg2rad(.5))
   correction=.9*correction+.1*measurement;used+=1
 for r in local:
  s,e=int(r['start']),int(r['end']);M=np.eye(3);C=np.eye(3)
  for k in range(s+20,e+1,20):M=M@inc[k]
  for k in range(s+10,e+1,10):C=C@mat(a[k],'clone')
  gt0=mat(a[s],'gt_abs');gt1=mat(a[e],'gt_abs');v=log((gt0.T@gt1).T@M);g=gt1.T@np.array([0.,0.,1.]);y=v@g
  for key,val in zip(('total','tilt','yaw'),(np.linalg.norm(v),np.linalg.norm(v-y*g),abs(y))):r['bias_'+key]=float(np.degrees(val))
  v=log((gt0.T@gt1).T@C);y=v@g
  for key,val in zip(('total','tilt','yaw'),(np.linalg.norm(v),np.linalg.norm(v-y*g),abs(y))):r['clone_chain_'+key]=float(np.degrees(val))
 for r in local:r['bias_updates_flight']=used
summary={}
for co in ('screen','confirm'):
 for sec in (1,2,5,10):
  group=[r for r in rows if r['cohort']==co and int(r['seconds'])==sec];accepted=[r for r in group if r['status']=='ok'];key=f'{co}_{sec}s'
  entry={'pairs':len(group),'accepted_count':len(accepted),'status':dict(Counter(r['status'] for r in group))}
  for subset,name in ((group,'all'),(accepted,'accepted')):
   entry[name]={}
   for method in ('gyro','trajectory','clone_chain','visual','bias'):
    values={}
    for axis in ('total','tilt','yaw'):
     v=[float(r[method+'_'+axis]) for r in subset if r.get(method+'_'+axis,'')!='']
     values[axis+'_rms_deg']=rms(v)
    entry[name][method]=values
  summary[key]=entry
flight={}
for ep in sorted({r['episode'] for r in rows}):
 flight[ep]={}
 for sec in (1,2,5,10):
  g=[r for r in rows if r['episode']==ep and int(r['seconds'])==sec];ok=[r for r in g if r['status']=='ok']
  flight[ep][sec]={'n':len(g),'accept':len(ok),'gyro_rms':rms([float(r['gyro_total']) for r in g]),'bias_rms':rms([float(r['bias_total']) for r in g]),'visual_rms_accepted':rms([float(r['visual_total']) for r in ok]),'gyro_rms_accepted':rms([float(r['gyro_total']) for r in ok]),'updates':g[0]['bias_updates_flight'] if g else 0}
(H/'summary.json').write_text(json.dumps({'cohorts':summary,'flights':flight},indent=2)+'\n')
with (H/'pairs_with_bias.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=sorted(set().union(*(x.keys() for x in rows))));w.writeheader();w.writerows(rows)
print(json.dumps({'cohorts':summary,'flights':flight},indent=2))
