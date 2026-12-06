#!/usr/bin/env python3
"""Export same-emission causal track snapshots as a separate companion shard."""
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
names=['endpoint_x_normalized','endpoint_y_normalized','age_vision_cycles','observation_count','first_observation_x','first_observation_y','last_observation_x','last_observation_y']
def export(log,base,out):
 z=np.load(base); n=len(z['anchor_ns']); ts=np.zeros((n,60,len(names)),np.float32);mask=np.zeros((n,60),np.uint8)
 index={int(t):i for i,t in enumerate(z['endpoint_ns'])};frames={}
 for line in Path(log).read_text().splitlines():
  t=line.split()
  if not t:continue
  if t[0]=='DS_ROW': frames[int(t[1])]=round(float(t[3])*1e9)
  elif t[0]=='DS_TRACK':
   frame,slot=int(t[1]),int(t[2]); i=index[frames[frame]]; assert 0<=slot<60
   ts[i,slot]=np.asarray(t[3:],np.float32);mask[i,slot]=1
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,endpoint_ns=z['endpoint_ns'],tracks=ts,track_mask=mask);tmp.replace(out)
 print(out,'rows',n,'nonempty',int(mask.any(axis=1).sum()),'mean live',float(mask.sum(axis=1).mean()),flush=True)
if __name__=='__main__': export(*sys.argv[1:])
