"""Timestamp keyed depth cache; zero denotes invalid optical-axis depth."""
from pathlib import Path
import numpy as np

class DepthCache:
 def __init__(self,path):
  self.data=np.load(Path(path),allow_pickle=False)
  self.ts=self.data['timestamps_ns'].astype(np.int64)
  self.maps={mode:self.data[mode] for mode in ('exact','cnn') if mode in self.data}
  if len(self.ts)==0 or np.any(np.diff(self.ts)<=0): raise ValueError('timestamps must be strictly increasing')
  for mode in ('exact','cnn'):
   if mode in self.maps and self.maps[mode].shape!=(len(self.ts),96,128): raise ValueError('bad depth shape')
 def get(self,timestamp_ns,mode):
  if mode=='off': return None
  if mode not in ('exact','cnn'): raise ValueError(mode)
  i=int(np.searchsorted(self.ts,int(timestamp_ns)))
  if i==len(self.ts) or self.ts[i]!=timestamp_ns: raise KeyError(timestamp_ns)
  z=np.asarray(self.maps[mode][i],dtype=np.float32)
  return np.ascontiguousarray(np.where(np.isfinite(z)&(z>0),z,0),dtype=np.float32)
