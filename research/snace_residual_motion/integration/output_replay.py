#!/usr/bin/env python3
"""Causal output-only replay over previously emitted production poses.

Corrections become visible at each K5 endpoint, and persist thereafter. This is
not filter feedback. No past output or filter state/covariance is changed.
"""
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
def rotation(q):
 q=q/np.linalg.norm(q,axis=1)[:,None]; x,y,z,w=q.T
 return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)
R=Path(__file__).resolve().parents[3]; H=Path(__file__).resolve().parent
B=R/'research/translation_epoch74_vsc/next/information/runs/production-3f6ba021'
E=R/'research/translation_epoch74_vsc/evaluation'

def run(alpha):
 rows=[]
 for split in ('original24','cal24'):
  d=json.loads((E/f'{split}_predictions.json').read_text())
  for f in d['flight_ids']:
   pred=[x for x in d['rows'] if x['flight_id']==f and x['horizon_frames']==5]
   p=next((B/f/'report/logs').glob('*/estimate.tum')); est=np.loadtxt(p)
   with zipfile.ZipFile(R.parent/'gen3/out/keep'/f'{f}.zip') as z:
    ep=json.loads(z.read(f+'/episode.json')); gt=np.loadtxt(io.BytesIO(z.read(f+'/mav0/state_groundtruth_estimate0/data.csv')),delimiter=',',comments='#')
   t=gt[:,0]*1e-9; assert est[0,0]>=t[0] and est[-1,0]<=t[-1]
   gpos=np.stack([np.interp(est[:,0],t,gt[:,k]) for k in (1,2,3)],axis=1)
   grot=rotation(gt[[np.argmin(abs(t-est[0,0]))]][:,[5,6,7,4]])[0]
   T=np.asarray(ep['config']['imu']['T_imu_cam']).reshape(4,4); assert np.linalg.norm(T[:3,3])<1e-12
   ref=(gpos-gpos[0])@grot@T[:3,:3]
   orient=rotation(est[:,4:8]); diff=np.zeros_like(est[:,1:4]); last=-1; count=0
   for x in sorted(pred,key=lambda q:q['raw_indices'][0]):
    a,b=x['raw_indices']; assert a>=last and b==a+5 and np.max(np.abs(est[[a,b],0]-x['timestamps_s']))<1e-9
    last=b; dpos=est[b,1:4]-est[a,1:4]; rot=orient[a]@T[:3,:3].T
    diff[b]+=alpha*(rot@np.asarray(x['prediction_body_m'])-dpos);count+=1
   shifted=est[:,1:4]+np.cumsum(diff,axis=0)
   base=np.linalg.norm(est[:,1:4]-ref,axis=1); corrected=np.linalg.norm(shifted-ref,axis=1)
   rows.append(dict(flight=f,split=split,asset=ep['meta']['flight']['catalog']+':'+ep['meta']['flight']['scene'],environment=ep['meta']['flight']['scene'],windows=count,base_ate=float(np.sqrt(np.mean(base**2))),ate=float(np.sqrt(np.mean(corrected**2)))))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--alpha',type=float,default=.065);p.add_argument('--out',type=Path,default=H/'output_epoch74.json');a=p.parse_args(); rows=run(a.alpha)
 a.out.write_text(json.dumps({'alpha':a.alpha,'rows':rows,'method':'causal output residual; frozen cached K5 predictions; no filter feedback; interpolated GT; RMSE'},indent=2)+'\n')
 print('flights',len(rows),'base',np.mean([r['base_ate'] for r in rows]),'corrected',np.mean([r['ate'] for r in rows]),flush=True)
