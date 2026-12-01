#!/usr/bin/env python3
"""Evaluate cached K5 CV and fitted combinations by independently measured motion regime."""
import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; src=P/'../../next/information'; d=np.load(src/'matched.npz'); old=json.loads((src/'receipt.json').read_text())
m=d['k']==5; x={k:d[k][m] for k in d.files}; y=x['target']; tr=np.isin(x['asset'],old['train_assets']); te=np.isin(x['asset'],old['test_assets'])
# Scalar weights sum to one, learned once on the development assets.
def fit(names):
 base=x[names[0]]; D=np.stack([x[k]-base for k in names[1:]],axis=2); beta=np.linalg.lstsq(D[tr].reshape(-1,len(names)-1),(y-base)[tr].reshape(-1),rcond=None)[0]; return base+np.einsum('nci,i->nc',D,beta),[float(1-beta.sum()),*beta.tolist()]
preds={k:x[k] for k in ('cv','post','net')}; weights={}
for names in [('post','cv'),('post','cv','net')]:
 key='+'.join(names); preds[key],weights[key]=fit(names)
def calc(q):
 out={'n':int(q.sum()),'flights':int(len(set(x['flight'][q]))),'assets':int(len(set(x['asset'][q])))}
 for name,p in preds.items():
  n=np.linalg.norm(p[q]-y[q],axis=1); out[name]={'mean_m':float(n.mean()),'vector_rmse_m':float(np.sqrt(np.mean(n*n)))}
 out['cv_better_than_post_fraction']=float(np.mean(np.linalg.norm(x['cv'][q]-y[q],axis=1)<np.linalg.norm(x['post'][q]-y[q],axis=1)))
 return out
# Both measures are actual window-averaged IMU summary magnitudes; accelerometer contains gravity.
reg={}
for field in ('ang','acc'):
 cuts=np.quantile(x[field][tr],[0,.5,.9,1]); bins=[]
 for i in range(3):
  lo,hi=cuts[i:i+2]; q=te & (x[field]>=lo) & ((x[field]<hi) if i<2 else (x[field]<=hi)); bins.append({'train_cut': [float(lo),float(hi)],'test':calc(q)})
 # Include possible test points outside training range.
 q=te & ((x[field]<cuts[0]) | (x[field]>cuts[-1])); reg[field]={'bins':bins,'outside_train_range':int(q.sum())}
out={'schema':'k5-cheap-motion-regimes-v1','source':'../../next/information/{matched.npz,receipt.json}','population':'K5 cached diagnostic flights; split by scene asset; test excludes forest','timing_axes':'Source asserts exposure timestamps and estimate/twist timestamps within 1 ns; anchor body CV = R_bc * camera-axis output velocity * exact exposure interval. GT labels use nearest sample <=2.501 ms, checked against direct GT displacement within 2 cm.','warning':'Offline post endpoint includes visual and other updates, CV uses anchor velocity; shared inputs and history preclude independent sensor interpretation. IMU acceleration norm includes gravity and is not translational acceleration. Angular norm is norm of window mean gyro, not direct trajectory turn angle.','weights':weights,'heldout':calc(te),'regimes_test':reg,'environment_all':{e:calc(x['env']==e) for e in sorted(set(x['env']))},'per_test_asset':{a:calc(te & (x['asset']==a)) for a in sorted(set(x['asset'][te]))}}
(P/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n'); print(json.dumps({'weights':weights,'heldout':out['heldout'],'regimes_test':reg},indent=2))
