#!/usr/bin/env python3
"""Held-out K5 offline combinations and residual covariance; no estimator replay."""
import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
source=P/'../../next/information'
d=np.load(source/'matched.npz'); old=json.loads((source/'receipt.json').read_text())
m=d['k']==5; x={k:d[k][m] for k in d.files}; y=x['target']; tr=np.isin(x['asset'],old['train_assets']); te=np.isin(x['asset'],old['test_assets'])
def metric(e):
 n=np.linalg.norm(e,axis=1); return {'n':len(n),'mean':float(n.mean()),'median':float(np.median(n)),'vector_rmse':float(np.sqrt(np.mean(n*n)))}
def fit(names):
 base=x[names[0]]; ds=[x[n]-base for n in names[1:]]; residual=y-base
 out={}
 for mode in ('scalar','matrix'):
  if mode=='scalar':
   # each coefficient is shared across body axes
   A=np.stack(ds,axis=-1).reshape(-1,len(ds)); beta=np.linalg.lstsq(A[np.repeat(tr,3)],residual[tr].reshape(-1),rcond=None)[0]; pred=base+np.einsum('nci,i->nc',np.stack(ds,axis=-1),beta)
  else:
   A=np.concatenate([np.ones((len(y),1))]+ds,axis=1); beta=np.linalg.lstsq(A[tr],residual[tr],rcond=None)[0]; pred=base+A@beta
  out[mode]={'coefficients':beta.tolist(),'test':metric((pred-y)[te]),'train':metric((pred-y)[tr]),'per_asset_test':{a:metric((pred-y)[te & (x['asset']==a)]) for a in sorted(set(x['asset'][te]))}}
 return out
errors={z:x[z]-y for z in ('post','net','cv')}
cov={}
for a in errors:
 for b in errors:
  cov[a+'__'+b]=np.cov(errors[a].T,errors[b].T,ddof=1)[:3,3:].tolist()
lag={}
# K5 starts every five frames; lags are consecutive non-overlapping windows in same flight.
index={(f,int(a)):i for i,(f,a) in enumerate(zip(x['flight'],x['a']))}
for lagnum in (1,2,4,8):
 pairs=[(i,index[(f,int(a)+5*lagnum)]) for i,(f,a) in enumerate(zip(x['flight'],x['a'])) if (f,int(a)+5*lagnum) in index]
 ii,jj=np.array(pairs).T
 lag[str(lagnum)]={'pairs':len(ii),'lag_seconds':lagnum*.25,'cross_covariance':{a+'__'+b:np.cov(errors[a][ii].T,errors[b][jj].T,ddof=1)[:3,3:].tolist() for a in errors for b in errors}}
cvnorm=np.linalg.norm(errors['cv'],axis=1); pnorm=np.linalg.norm(errors['post'],axis=1)
r={'schema':'k5-extended-information-v1','source':'../../next/information/matched.npz and receipt.json','split':'same SHA-256 scene asset split as source','interpretation':'Offline fitted combinations; post includes endpoint production updates. CV uses anchor post-frame velocity. Covariances use body axes at each window anchor, not a shared fixed frame. Lag pairs share flight but not necessarily contiguous data.','n':len(y),'train_n':int(tr.sum()),'test_n':int(te.sum()),'baselines_test':{z:metric(e[te]) for z,e in errors.items()},'combinations':{'+'.join(names):fit(names) for names in [('post','cv'),('net','cv'),('post','net'),('post','net','cv')]},'same_window_residual_covariance_m2':cov,'lagged_residual_covariance_m2':lag,'cv_vs_post':{'all_cv_better_fraction':float(np.mean(cvnorm<pnorm)),'test_cv_better_fraction':float(np.mean(cvnorm[te]<pnorm[te])),'mean_error_difference_cv_minus_post_m':float(np.mean(cvnorm-pnorm)),'test_mean_error_difference_cv_minus_post_m':float(np.mean(cvnorm[te]-pnorm[te])),'by_environment':{e:{'n':int(q.sum()),'cv_better_fraction':float(np.mean(cvnorm[q]<pnorm[q])),'cv':metric(errors['cv'][q]),'post':metric(errors['post'][q])} for e in sorted(set(x['env'])) if (q:=x['env']==e).sum()},'by_asset_test':{a:{'n':int(q.sum()),'cv_better_fraction':float(np.mean(cvnorm[q]<pnorm[q])),'mean_cv_minus_post':float(np.mean(cvnorm[q]-pnorm[q]))} for a in sorted(set(x['asset'][te])) if (q:=te & (x['asset']==a)).sum()}}}
(P/'extended_receipt.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
print(json.dumps({'baselines_test':r['baselines_test'],'combinations':{n:{mode:rr[mode]['test'] for mode in rr} for n,rr in r['combinations'].items()},'cv_vs_post':{k:v for k,v in r['cv_vs_post'].items() if k not in ('by_environment','by_asset_test')}},indent=2))
