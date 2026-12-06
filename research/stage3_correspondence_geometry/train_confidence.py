#!/usr/bin/env python3
"""Small, unattended leave-one-flight-out confidence baseline; no network or rendering."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
FEATURES=['fb_px','photometric','matched_displacement_px']
def fit(x,y,steps=500,lr=.1,l2=.01):
 mu=x.mean(0); sd=x.std(0);sd[sd<1e-8]=1; X=np.c_[np.ones(len(x)),(x-mu)/sd]; w=np.zeros(X.shape[1])
 for _ in range(steps):
  p=1/(1+np.exp(-np.clip(X@w,-30,30))); grad=X.T@(p-y)/len(y);grad[1:]+=l2*w[1:];w-=lr*grad
 return mu,sd,w
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--samples',type=Path,default=D/'confidence_samples.json');ap.add_argument('--output',type=Path,default=D/'confidence_cv.json');ap.add_argument('--model-output',type=Path,help='Optional model fit on all supplied flights; never evaluate it on these flights');a=ap.parse_args()
 data=json.loads(a.samples.read_text())['samples'];x=np.array([[r[k] for k in FEATURES] for r in data],float);y=np.array([r['correct_2px'] for r in data],float);fl=np.array([r.get('asset_key',r['flight']) for r in data]);scores=np.empty(len(y)); folds={}
 if len(set(fl))<2:raise ValueError('Need at least two flights for grouped evaluation')
 for flight in sorted(set(fl)):
  test=fl==flight;mu,sd,w=fit(x[~test],y[~test]);scores[test]=1/(1+np.exp(-np.clip(np.c_[np.ones(test.sum()),(x[test]-mu)/sd]@w,-30,30)));folds[flight]={'train_flights':sorted(set(fl[~test])),'test_samples':int(test.sum())}
 thresholds={}
 for th in (.5,.7,.9):
  keep=scores>=th; thresholds[str(th)]={'retained':int(keep.sum()),'fraction':float(keep.mean()),'precision':float(y[keep].mean()) if keep.any() else None,'recall':float(y[keep].sum()/y.sum()) if y.sum() else None}
 result={'source_sha256':hashlib.sha256(a.samples.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'features':FEATURES,'label':'visible and reprojection error <= 2px','evaluation':'leave-one-asset-out when asset keys supplied; otherwise leave-one-flight-out; validation flights also used for depth model selection','samples':len(y),'base_precision':float(y.mean()),'brier':float(np.mean((scores-y)**2)),'thresholds':thresholds,'folds':folds}
 a.output.write_text(json.dumps(result,indent=2)+'\n')
 if a.model_output:
  mu,sd,w=fit(x,y);a.model_output.write_text(json.dumps({'features':FEATURES,'mean':mu.tolist(),'std':sd.tolist(),'weights':w.tolist(),'training_flights':sorted(set(fl)),'source_sha256':result['source_sha256']},indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
