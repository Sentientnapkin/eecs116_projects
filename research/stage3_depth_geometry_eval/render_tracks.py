#!/usr/bin/env python3
"""Render single center rays for the fixed VAL LK tracks, with GT visibility."""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0,'/data/backups/rganapa/Sebastian/gen3/research/i5')
from rr import Flight, make_renderer
import hyperlux
from hyperlux.camera import Depth
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
BASE=Path('/data/backups/rganapa/Sebastian')
OUT=ROOT/'research/stage3_depth_geometry_eval'
RECORDS=json.loads((OUT/'frozen_manifest.json').read_text())['val']
EIDS=[x["id"] for x in RECORDS]
B=256
cv2.setNumThreads(1)
def track(a,b):
 p=cv2.goodFeaturesToTrack(a,maxCorners=350,qualityLevel=.012,minDistance=5,blockSize=5)
 if p is None:return np.empty((0,2)),np.empty((0,2))
 q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
 back,sb,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
 a=p[:,0]; b=q[:,0];fb=np.linalg.norm(back[:,0]-a,axis=1);h,w=aimg_shape
 good=(s[:,0]>0)&(sb[:,0]>0)&(fb<1.2)&(b[:,0]>=1)&(b[:,0]<w-1)&(b[:,1]>=1)&(b[:,1]<h-1)
 return a[good].astype(float),b[good].astype(float)
def query(r, base, xy, K):
 # Camera rows encode d00, du, dv over the full image. Recenter one-pixel
 # camera so its central ray is the specified 128x96 pixel-center bearing.
 n=len(xy); out=[]
 for start in range(0,n,B):
  pts=xy[start:start+B]; rows=np.repeat(base[None,:],B,axis=0)
  # Unit-camera's d00+du/2+dv/2 is camera forward; du/|du| right,
  # dv/|dv| down. Recenter while preserving those differentials.
  d=base[3:6]+base[6:9]/2+base[9:12]/2
  right=base[6:9]/np.linalg.norm(base[6:9]); down=base[9:12]/np.linalg.norm(base[9:12]); scale=np.linalg.norm(d)
  rays=d[None,:]+scale*((pts[:,0]-K[0,2])/K[0,0])[:,None]*right+scale*((pts[:,1]-K[1,2])/K[1,1])[:,None]*down
  rows[:len(pts),3:6]=rays-base[6:9]/2-base[9:12]/2
  r.set_cameras(rows);r.render();r.synchronize();z=next(iter(r.outputs.values())).read().copy().reshape(B,-1)[:len(pts),0]
  # The renderer defines optical axis from the unchanged camera differentials;
  # its depth remains Z in the original frame after shifting the center ray.
  out.extend(z.tolist())
 return np.asarray(out)
for eid in EIDS:
 if (OUT/(eid+'.json')).exists(): continue
 rec=next(x for x in RECORDS if x['id']==eid)
 f=Flight(ROOT/'research/stage2_depth_full/metadata/val'/(eid+'.metadata.zip'))
 labels=np.load(rec['path']);raw=np.load(BASE/'gen3/agents/net/cache/val'/(eid+'.npz'));K=labels['K'].astype(float);Ki=np.linalg.inv(K)
 scene=json.loads(Path(rec['receipt_path']).read_text())['scene_geometry'];sc=hyperlux.load_scene(scene,fidelity='high',preserve_instances=True)
 r=make_renderer(1,1,B,[Depth()]);r.init(sc)
 rows=[]
 for j,ci in enumerate(labels['cache_frame_indices']):
  ci=int(ci);end=ci+2;aimg_shape=raw['frames0'][ci].shape;p,q=track(raw['frames0'][ci],raw['frames0'][end]);t0=f.ft[ci*5];t1=f.ft[end*5]
  row0=f.cam_row(r,t0);row1=f.cam_row(r,t1);z=query(r,row0,p,K)
  R0,c0=f.cam_world(t0);R1,c1=f.cam_world(t1);R=R1.T@R0;t=R1.T@(c0-c1)
  X=(np.c_[p,np.ones(len(p))]@Ki.T)*z[:,None];X2=X@R.T+t;proj=X2@K.T;proj=proj[:,:2]/proj[:,2,None]
  valid=np.isfinite(z)&(z>0)&(X2[:,2]>0)&np.isfinite(proj).all(axis=1)&(proj[:,0]>=0)&(proj[:,0]<=127)&(proj[:,1]>=0)&(proj[:,1]<=95)
  z2=np.full(len(z),np.nan);z2[valid]=query(r,row1,proj[valid],K)
  # An oracle visibility test at the projected true surface position, with a
  # small metric tolerance for float32 ray tracing and numerical reprojection.
  visible=valid&np.isfinite(z2)&(z2>0)&(np.abs(z2-X2[:,2])<=np.maximum(.03,.01*X2[:,2]))
  # Compare exact rays at integer pixels to the previously rendered map.
  xy=np.array([[32.,24.],[64.,48.],[96.,72.]])
  check=query(r,row0,xy,K);stored=labels['depth'][j,xy[:,1].astype(int),xy[:,0].astype(int)].astype(float)
  rows.append(dict(window_id=f'{eid}:{j}:{ci}->{end}',p=p.tolist(),q=q.tolist(),depth=z.tolist(),projected=proj.tolist(),depth_second=z2.tolist(),visible=visible.tolist(),sample_check=dict(xy=xy.tolist(),exact=check.tolist(),saved=stored.tolist())))
  print(eid,j,len(p),int(visible.sum()),'check',np.round(check-stored,3),flush=True)
 (OUT/(eid+'.json')).write_text(json.dumps(rows,allow_nan=True)+'\n')
