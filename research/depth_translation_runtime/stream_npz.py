#!/usr/bin/env python3
"""Stream timestamped sensor NPZ through the persistent runtime and print JSONL."""
import argparse,json
import numpy as np
from runtime import DepthTranslationRuntime

def main():
 p=argparse.ArgumentParser();p.add_argument('input',help='NPZ with timestamps_ns, frames0, Rcum0, K, Tbc');p.add_argument('--checkpoint');p.add_argument('--stage',choices=('expanded','full'),default='expanded');p.add_argument('--interval-ns',type=int,default=500_000_000);p.add_argument('--max-gap-ns',type=int,default=1_000_000_000);a=p.parse_args()
 data=np.load(a.input,allow_pickle=False);names=('timestamps_ns','frames0','Rcum0','K','Tbc');missing=set(names)-set(data.files)
 if missing:raise ValueError('missing sensor fields: '+', '.join(sorted(missing)))
 times=data['timestamps_ns'];frames=data['frames0'];rot=data['Rcum0'];K=data['K'];Tbc=data['Tbc']
 if times.ndim!=1 or times.dtype.kind not in 'iu' or len(times)!=len(frames) or len(rot)!=len(frames):raise ValueError('timestamps_ns must be integer and align with frames and rotations')
 if K.shape==(4,):fx,fy,cx,cy=K;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],float)
 rt=DepthTranslationRuntime(a.checkpoint,a.stage,a.interval_ns,a.max_gap_ns)
 for ts,im,R in zip(times,frames,rot):
  out=rt.push(ts,im,K,R,Tbc)
  if out is not None:print(json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
