#!/usr/bin/env python3
"""Triangulate traced KLT associations under renderer GT poses; explicitly a proxy, not renderer correspondence GT."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects');sys.path.insert(0,str(ROOT))
from research.stage1_20261128.dense_depth.query_dense_depth import query as query_half
def query_native(depth, valid, u, v):
 h,w=valid.shape
 if not np.isfinite(u+v) or u<0 or v<0 or u>=w-1 or v>=h-1:return None,'bounds'
 x,y=int(np.floor(u)),int(np.floor(v));p=depth[y:y+2,x:x+2].astype(np.float64);m=valid[y:y+2,x:x+2]
 if not bool(m.all()) or not bool(np.isfinite(p).all()) or bool((p<=0).any()):return None,'invalid'
 med=float(np.median(p));spread=float(p.max()-p.min())
 if spread>max(.03,.01*med):return None,'discontinuity'
 a,b=u-x,v-y;z=(1-a)*(1-b)*p[0,0]+a*(1-b)*p[0,1]+(1-a)*b*p[1,0]+a*b*p[1,1]
 return float(z),'hit'
EP='s3v3va-wa-9300300'; D=ROOT/'research/stage1_20261128/depth'
NPZ=D/'out'/(EP+'_depth320.npz')
TRACES={'baseline':D/'track_depth_trace.txt','finite10_changed':D/'measurement_runs/finite10-07af9f54'/EP/'report/logs/dc7e1f94d9607a595e7d8468dab5ea0eeaae273b/stderr.txt'}
with np.load(NPZ) as zf:
 depth=zf['depth']; valid=zf['valid']; Twc=zf['T_wc']; K=zf['K']
fx=float(K[0,0]);fy=float(K[1,1]);cx=float(K[0,2]);cy=float(K[1,2])
def parse(path):
 groups={}
 for line in path.read_text(errors='replace').splitlines():
  p=line.split()
  if len(p)<8 or p[0]!='DTR':continue
  try:
   fr,upd,tid,k=map(int,p[1:5]);u,v,z=map(float,p[5:8])
  except:continue
  groups.setdefault((upd,tid),[]).append((fr,k,u,v,z))
 return groups
def summarize(path):
 G=parse(path); errs_direct=[];errs_half=[]; pix=[]; ntracks=0; nobs=0; usable=0
 for key,obs in G.items():
  obs=sorted(obs,key=lambda q:q[1]); nobs+=len(obs)
  if len(obs)<3:continue
  A=np.zeros((3,3));b=np.zeros(3);valid_obs=[]
  for fr,k,u,v,zfilt in obs:
   if not (0<=fr<len(depth)):continue
   T=Twc[fr]; R=T[:3,:3]; p=T[:3,3]; rayc=np.array([(u-cx)/fx,(v-cy)/fy,1.]); ray=R@rayc; ray/=np.linalg.norm(ray); M=np.eye(3)-np.outer(ray,ray);A+=M;b+=M@p;valid_obs.append((fr,k,u,v,R,p))
  if len(valid_obs)<3:continue
  try:P=np.linalg.solve(A,b)
  except np.linalg.LinAlgError:continue
  reproj=[]; zfirst=None; dquery=None; hquery=None
  for fr,k,u,v,R,p in valid_obs:
   pc=R.T@(P-p)
   if pc[2]<=0:continue
   uv=np.array([fx*pc[0]/pc[2]+cx,fy*pc[1]/pc[2]+cy]);reproj.append(float(np.linalg.norm(uv-[u,v])))
   if k==0:
    zfirst=float(pc[2]);dquery,_=query_native(depth[fr],valid[fr],u,v);hquery,_=query_native(depth[fr],valid[fr],(u+.5)*.5-.5,(v+.5)*.5-.5)
  if zfirst is None or dquery is None or hquery is None or not reproj:continue
  ntracks+=1; pix.append(float(np.median(reproj)))
  if float(np.median(reproj)) > 3.0: continue
  usable+=1; errs_direct.append(abs(float(dquery)-zfirst));errs_half.append(abs(float(hquery)-zfirst))
 def stats(x):return {'count':len(x),'median_abs_m':float(np.median(x)) if x else None,'p90_abs_m':float(np.quantile(x,.9)) if x else None,'mean_abs_m':float(np.mean(x)) if x else None}
 return {'input_observations':nobs,'group_count':len(G),'tracks_median_reprojection_le_3px':usable,'triangulated_association_reprojection_px':{'median':float(np.median(pix)) if pix else None,'p90':float(np.quantile(pix,.9)) if pix else None},'depth_minus_GTpose_triangulated_point_anchor_Z_abs':{'native_guest_pixel_lookup':stats(errs_direct),'extra_half_scale_lookup':stats(errs_half)},'proxy_definition':'Track KLT coordinates grouped by evaluator update and track id, triangulated with renderer GT camera poses (T_wc); compare anchor optical-Z with renderer depth lookup at observed pixel. This is not renderer exact-correspondence GT; track association, timing, blur, and triangulation error remain.'}
result={'episode':EP,'renderer_K':K.tolist(),'T_wc_frame':'renderer world-camera extrinsics','tracks':{k:summarize(v) for k,v in TRACES.items()}}
out=ROOT/'research/stage1_20261128/depth_fusion_audit/gt_pose_track_proxy.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
