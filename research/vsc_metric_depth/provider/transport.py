"""Guest-owned per-exposure map transport; all arms consume identical sensor packets."""
import numpy as np
from cache import DepthCache

class DepthTransport:
 def __init__(self,guest,cache,mode):
  self.guest=guest;self.cache=cache;self.mode=mode
  self.exports=guest.instance.exports(guest.store)
 def before_step(self,timestamp_ns):
  g=self.guest;e=self.exports
  if self.mode=='off':
   g._guard(lambda:e['depth_set'](g.store,-1));return
  try: depth=self.cache.get(timestamp_ns,self.mode)
  except KeyError: depth=None
  if depth is None:
   g._guard(lambda:e['depth_set'](g.store,-1));return False
  ptr=g._guard(lambda:e['depth_buffer'](g.store))
  raw=depth.astype('<f4',copy=False).tobytes(order='C')
  if ptr<0 or ptr+len(raw)>g.memory.data_len(g.store): raise ValueError('depth buffer out of guest bounds')
  g.memory.write(g.store,raw,ptr)
  g._guard(lambda:e['depth_set'](g.store,int(timestamp_ns)));return True

def playback(ep,guests,cache,modes,on_step=None,before_step=None):
 """Run lockstep frames; callback receives (frame index, timestamp, states, guests)."""
 import cv2
 trans={k:DepthTransport(g,cache,modes[k]) for k,g in guests.items()}
 resolutions={g.resolution for g in guests.values()}
 if len(resolutions)!=1:raise ValueError('arms must share resolution')
 res=next(iter(resolutions))
 for g in guests.values():g.init(ep.guest(res))
 for i,(ts,t) in enumerate(zip(ep.stamps,ep.times)):
  packet,_=ep.window(i);frame=cv2.resize(ep.image(i),res,interpolation=cv2.INTER_AREA)
  if frame.ndim==2:frame=np.repeat(frame[...,None],3,axis=2)
  states={}
  for k,g in guests.items():
   trans[k].before_step(int(ts))
   if before_step:before_step(i,k,g)
   states[k]=g.step(float(t),frame,packet)
  if on_step:on_step(i,int(ts),states,guests)
