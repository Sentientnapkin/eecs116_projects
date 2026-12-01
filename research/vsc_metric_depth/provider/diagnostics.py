#!/usr/bin/env python3
"""Depth residuals at image-tracked locations; descriptive, not visibility filtered."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'research/depth_translation_playback'))
from playback import SensorEpisode
from cache import DepthCache

def corr(a,b):
 if len(a)<3 or np.std(a)==0 or np.std(b)==0:return None
 return float(np.corrcoef(a,b)[0,1])
def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('cache',type=Path);p.add_argument('output',type=Path);a=p.parse_args();cache=DepthCache(a.cache);ep=SensorEpisode(a.archive,len(cache.ts))
 if not np.array_equal(ep.stamps,cache.ts):raise ValueError('timestamp mismatch')
 residuals=[];temporal_x=[];temporal_y=[];spatial_x=[];spatial_y=[];prev=None;last={}
 for i,ts in enumerate(ep.stamps):
  image=cv2.resize(ep.image(i),(128,96),interpolation=cv2.INTER_AREA)
  if image.ndim==3:image=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
  pts=cv2.goodFeaturesToTrack(image,250,.012,5,blockSize=5);points=np.empty((0,2)) if pts is None else pts[:,0,:]
  z=cache.get(int(ts),'exact');pred=cache.get(int(ts),'cnn')
  def sample(xy):
   xy=np.rint(xy).astype(int);good=(xy[:,0]>=0)&(xy[:,0]<128)&(xy[:,1]>=0)&(xy[:,1]<96);out=np.full(len(xy),np.nan);ind=np.where(good)[0];x=xy[ind,0];y=xy[ind,1];zz=z[y,x];pp=pred[y,x];ok=(zz>0)&(pp>0);out[ind[ok]]=np.log(pp[ok]/zz[ok]);return out
  e=sample(points);valid=e[np.isfinite(e)];residuals.extend(valid.tolist())
  if len(valid)>1:spatial_x.extend(valid[:-1]);spatial_y.extend(valid[1:])
  if prev is not None and len(last['points']):
   q,status,_=cv2.calcOpticalFlowPyrLK(prev,image,last['points'][:,None,:].astype(np.float32),None,winSize=(21,21),maxLevel=3)
   if q is not None:
    v=sample(q[:,0,:]);m=(status[:,0]>0)&np.isfinite(v)&np.isfinite(last['errors']);temporal_x.extend(last['errors'][m]);temporal_y.extend(v[m])
  prev=image;last={'points':points,'errors':e}
 x=np.array(residuals);result={'episode':ep.name,'frames':len(ep.stamps),'samples':len(x),'log_depth_error_median':float(np.median(x)) if len(x) else None,'absolute_log_depth_error_median':float(np.median(np.abs(x))) if len(x) else None,'adjacent_track_pair_count':len(temporal_x),'adjacent_track_log_error_correlation':corr(temporal_x,temporal_y),'within_frame_pair_count':len(spatial_x),'within_frame_log_error_correlation':corr(spatial_x,spatial_y),'scope':'LK selected image tracks; nearest depth-grid sample; oracle exact grid used only for diagnostic; no GT visibility filtering; pairs are correlated and not independent'}
 a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
