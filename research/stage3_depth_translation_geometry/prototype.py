#!/usr/bin/env python3
"""Standalone depth + tracked-feature metric translation diagnostic.

No estimator integration. Uses only the fixed three-flight validation slice.
Each labeled depth frame is paired with the cached grayscale image two cache
steps later (0.5 s); translation is solved from LK correspondences and a known
relative rotation.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, time, zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/data/backups/rganapa/Sebastian/eecs116_projects')
BASE=Path('/data/backups/rganapa/Sebastian')
OUT=ROOT/'research/stage3_depth_translation_geometry'
DEPTH=ROOT/'research/stage2_depth_full'
CACHE=BASE/'gen3/agents/net/cache/val'
FLIGHTS=['s3v3va-fo-9300479','s3v3va-ro-9300009','s3v3va-wa-9300313']
META=DEPTH/'metadata/val'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def skew(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]],dtype=np.float64)

def quat_R(q): # wxyz
    w,x,y,z=np.asarray(q,dtype=np.float64); n=np.linalg.norm([w,x,y,z]); w,x,y,z=np.array([w,x,y,z])/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def read_meta(eid):
    p=META/(eid+'.metadata.zip')
    with zipfile.ZipFile(p) as z:
        ep=json.loads(z.read(eid+'/episode.json'))
        gn=eid+'/mav0/state_groundtruth_estimate0/data.csv'
        cn=eid+'/mav0/cam0/data.csv'
        g=np.loadtxt(z.open(gn),delimiter=',',comments='#')
        c=[]
        for line in z.read(cn).decode().splitlines():
            if line and not line.startswith('#'):c.append(int(line.split(',')[0]))
    return ep,g,np.asarray(c,dtype=np.int64)

def interp_pose(g,t_ns):
    # Groundtruth is sampled at 200 Hz. Position interpolation and quaternion SLERP.
    ts=g[:,0]; k=int(np.searchsorted(ts,t_ns)); k=max(1,min(k,len(ts)-1)); a,b=g[k-1],g[k]
    u=float(np.clip((t_ns-a[0])/(b[0]-a[0]),0,1))
    p=(1-u)*a[1:4]+u*b[1:4]
    qa=a[4:8][[0,1,2,3]]; qb=b[4:8][[0,1,2,3]]
    qa=qa/np.linalg.norm(qa);qb=qb/np.linalg.norm(qb); dot=float(qa@qb)
    if dot<0:qb=-qb;dot=-dot
    if dot>0.9995:q=qa+u*(qb-qa);q/=np.linalg.norm(q)
    else:
        th=math.acos(np.clip(dot,-1,1));q=(math.sin((1-u)*th)*qa+math.sin(u*th)*qb)/math.sin(th)
    return p,quat_R(q)

def track(im1,im2):
    p1=cv2.goodFeaturesToTrack(im1,maxCorners=350,qualityLevel=.012,minDistance=5,blockSize=5)
    if p1 is None:return np.empty((0,2)),np.empty((0,2)),{'detected':0,'lk':0,'fb':0}
    p2,st,e=cv2.calcOpticalFlowPyrLK(im1,im2,p1,None,winSize=(21,21),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    back,stb,_=cv2.calcOpticalFlowPyrLK(im2,im1,p2,None,winSize=(21,21),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    a=p1[:,0,:];b=p2[:,0,:];fb=np.linalg.norm(back[:,0,:]-a,axis=1)
    h,w=im1.shape
    good=(st[:,0]>0)&(stb[:,0]>0)&(fb<1.2)&(b[:,0]>=1)&(b[:,0]<w-1)&(b[:,1]>=1)&(b[:,1]<h-1)
    return a[good].astype(np.float64),b[good].astype(np.float64),{'detected':int(len(p1)),'lk':int(st.sum()),'fb':int(good.sum())}

def sample_depth(z,valid,xy):
    x=np.clip(xy[:,0],0,z.shape[1]-1);y=np.clip(xy[:,1],0,z.shape[0]-1)
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);x1=np.minimum(x0+1,z.shape[1]-1);y1=np.minimum(y0+1,z.shape[0]-1)
    ok=valid[y0,x0]&valid[y0,x1]&valid[y1,x0]&valid[y1,x1]
    # Conservative validity avoids interpolating across a rendered depth edge.
    dz=np.stack([z[y0,x0],z[y0,x1],z[y1,x0],z[y1,x1]],axis=1)
    zz=(1-(x-x0))*(1-(y-y0))*dz[:,0]+(x-x0)*(1-(y-y0))*dz[:,1]+(1-(x-x0))*(y-y0)*dz[:,2]+(x-x0)*(y-y0)*dz[:,3]
    return zz,ok

def solve_translation(xyz, rays2, R, seed):
    n=len(xyz)
    if n<6:return None,{'status':'too_few_depth_tracks','tracks':n,'inliers':0}
    # Cross(b2, R X1 + t)=0. Solve only translation; robust consensus uses
    # metric orthogonal-line residual with depth-dependent normalization.
    A=np.concatenate([skew(b) for b in rays2],axis=0)
    q=np.concatenate([-skew(b)@(R@x) for b,x in zip(rays2,xyz)])
    rng=np.random.default_rng(seed); best=np.zeros(n,dtype=bool); best_count=0
    # Three tracks provide at least six independent scalar constraints in general.
    for _ in range(180):
        ix=rng.choice(n,3,replace=False)
        try:t=np.linalg.lstsq(A.reshape(n,3,3)[ix].reshape(-1,3),q.reshape(n,3)[ix].reshape(-1),rcond=None)[0]
        except np.linalg.LinAlgError:continue
        residual=np.linalg.norm(np.cross(rays2,(xyz@R.T)+t),axis=1)
        # Residual is in meters, normalized by bearing strength only.
        inl=residual<0.22
        if inl.sum()>best_count:best,best_count=inl,inl.sum()
    if best_count<6:return None,{'status':'ransac_no_consensus','tracks':n,'inliers':int(best_count)}
    w=best.astype(float)
    t=np.zeros(3)
    for _ in range(8):
        Aw=A.reshape(n,3,3)*np.sqrt(w)[:,None,None];qw=q.reshape(n,3)*np.sqrt(w)[:,None]
        sv=np.linalg.svd(Aw.reshape(-1,3),compute_uv=False)
        if sv[-1]<1e-7:return None,{'status':'rank_deficient','tracks':n,'inliers':int(best_count),'singular_values':sv.tolist()}
        t=np.linalg.lstsq(Aw.reshape(-1,3),qw.reshape(-1),rcond=None)[0]
        res=np.linalg.norm(np.cross(rays2,(xyz@R.T)+t),axis=1)
        # bounded Huber IRLS; cap to preserve consensus.
        w=np.where(res<.18,1.0,.18/np.maximum(res,1e-9))*best
    res=np.linalg.norm(np.cross(rays2,(xyz@R.T)+t),axis=1)
    inl=(res<.22)&best
    X2=(xyz@R.T)+t
    cheir=int(np.sum((xyz[:,2]>0)&(X2[:,2]>0)&inl))
    par=np.linalg.norm(np.cross(rays2,(xyz@R.T)),axis=1)
    return t,{'status':'ok','tracks':n,'inliers':int(inl.sum()),'inlier_fraction':float(inl.sum()/n),
        'median_residual_m':float(np.median(res[inl])) if inl.any() else None,
        'cheiral_inliers':cheir,'parallax_median':float(np.median(par[inl])) if inl.any() else None,
        'singular_values':sv.tolist(),'condition':float(sv[0]/sv[-1])}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--limit',type=int,default=60);a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); run=OUT/'results.json'; partial=OUT/'partial.json'
    prior=json.loads(partial.read_text()) if a.resume and partial.is_file() else {'windows':[],'status':'running'}
    done={x['window_id'] for x in prior['windows']}
    torch.set_num_threads(1);cv2.setNumThreads(1)
    cfg=json.loads((DEPTH/'config.json').read_text()); cfg.update({'width':16,'min_depth_m':0.1,'max_depth_m':100.0})
    stage='expanded'; ck=DEPTH/'artifacts/expanded/checkpoint_best.pt'
    checkpoint=torch.load(ck,map_location='cpu',weights_only=False)
    modelmod=__import__('importlib.util').util
    spec=modelmod.spec_from_file_location('stage2_depth_model',DEPTH/'model.py');mod=modelmod.module_from_spec(spec);spec.loader.exec_module(mod)
    net=mod.build_model(torch,cfg['width'],cfg['min_depth_m'],cfg['max_depth_m']);net.load_state_dict(checkpoint['model']);net.eval()
    cmeta={}
    for eid in FLIGHTS:
        arr=np.load(DEPTH.parent/'stage2_depth_data/out'/(eid+'.npz'))
        raw=np.load(CACHE/(eid+'.npz'))
        _,gt,camtimes=read_meta(eid)
        K=arr['K'].astype(float); Kinv=np.linalg.inv(K); Rbc=raw['Tbc'][:3,:3].astype(float); rbc=raw['Tbc'][:3,3].astype(float)
        preds=[]
        for j,ci in enumerate(arr['cache_frame_indices']):
            gray=raw['frames0'][ci].astype(np.float32)/255.; h,w=gray.shape; yy,xx=np.mgrid[:h,:w].astype(np.float32)
            inp=torch.from_numpy(np.stack([gray,(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1]],0)[None].astype(np.float32))
            with torch.no_grad(): z=F.interpolate(torch.exp(net(inp))[:,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
            preds.append(z)
        preds=np.stack(preds)
        for j,ci in enumerate(arr['cache_frame_indices']):
            if len(prior['windows'])>=a.limit:break
            end=int(ci)+2
            if end>=len(raw['frames0']):continue
            wid=f'{eid}:{j}:{int(ci)}->{end}'
            if wid in done:continue
            p1,p2,tc=track(raw['frames0'][ci],raw['frames0'][end])
            if len(p1):
                gt_valid=arr['valid'][j].astype(bool)&~arr['edge'][j].astype(bool)
                d,ok=sample_depth(arr['depth'][j].astype(np.float32),gt_valid,p1)
                pred=preds[j];dp,okp=sample_depth(pred,np.isfinite(pred)&(pred>0.1),p1)
                keep=ok&np.isfinite(d)&(d>0.1)&(d<100)
                keep_p=okp&np.isfinite(dp)&(dp>0.1)&(dp<100)
                b1=np.c_[p1,np.ones(len(p1))]@Kinv.T;b2=np.c_[p2,np.ones(len(p2))]@Kinv.T
                b1/=np.maximum(b1[:,2,None],1e-9);b2/=np.maximum(b2[:,2,None],1e-9)
            else:
                d=dp=np.empty(0);keep=keep_p=np.zeros(0,bool);b1=b2=np.empty((0,3))
            # cache index corresponds to original camera frame index * 5; camera CSV
            # timestamps are the actual exposure midpoints.
            k0=min(int(ci)*5,len(camtimes)-1);k1=min(end*5,len(camtimes)-1)
            t0,p0=interp_pose(gt,int(camtimes[k0]));t1,p1gt=interp_pose(gt,int(camtimes[k1]))
            Rwc0=p0@Rbc;Rwc1=p1gt@Rbc
            Rgt=Rwc1.T@Rwc0
            Rg0=raw['Rcum0'][ci].astype(float);Rg1=raw['Rcum0'][end].astype(float)
            Rb01=Rg1.T@Rg0 # maps body-older coordinates into body-newer coordinates
            Rgyro=Rbc.T@Rb01@Rbc
            # Older-body displacement GT, with camera/body lever arm correction.
            Rwb0=Rwc0@Rbc.T;Rwb1=Rwc1@Rbc.T
            db_gt=Rwb0.T@(t1-t0) - (Rwb0.T@Rwb1@rbc-rbc)
            row={'window_id':wid,'id':eid,'setting_class':eid.split('-')[1][:2],'label_index':j,
                'cache_indices':[int(ci),end],'dt_s':float((camtimes[k1]-camtimes[k0])*1e-9),
                'frontend':tc,'rotation_gt_deg':float(np.rad2deg(np.arccos(np.clip((np.trace(Rgyro.T@Rgt)-1)/2,-1,1)))),
                'gt_body_displacement_m':db_gt.tolist(),'arms':{}}
            for arm,zuse,validuse,Ruse in [
                ('gt_depth_gt_rotation',d,keep,Rgt),('gt_depth_gyro_rotation',d,keep,Rgyro),
                ('learned_depth_gt_rotation',dp,keep_p,Rgt),('learned_depth_gyro_rotation',dp,keep_p,Rgyro)]:
                ids=np.flatnonzero(validuse)
                if len(ids):
                    xyz=b1[ids]*zuse[ids,None]
                    seed=int.from_bytes(hashlib.sha256((wid+arm).encode()).digest()[:4],'little')
                    t_est,diag=solve_translation(xyz,b2[ids],Ruse,seed=seed)
                else:t_est,diag=None,{'status':'no_valid_depth_tracks','tracks':0,'inliers':0}
                if t_est is not None:
                    dp_cam=-Ruse.T@t_est
                    db=Rbc@dp_cam-(Rwb0.T@Rwb1@rbc-rbc)
                    err=db-db_gt; norm=float(np.linalg.norm(err)); gt_norm=float(np.linalg.norm(db_gt)); est_norm=float(np.linalg.norm(db))
                    diag.update({'displacement_body_m':db.tolist(),'endpoint_norm_error_m':norm,
                        'direction_error_deg':float(np.rad2deg(np.arccos(np.clip(db@db_gt/max(est_norm*gt_norm,1e-12),-1,1)))),
                        'speed_equiv_error_mps':norm/max(row['dt_s'],1e-9), 'estimated_norm_m':est_norm,
                        'ground_truth_norm_m':gt_norm})
                row['arms'][arm]=diag
            prior['windows'].append(row)
            partial.write_text(json.dumps(prior,indent=2)+'\n')
    prior['status']='complete' if len(prior['windows'])>=min(a.limit,60) else 'complete_bounded'
    prior['finished_unix']=time.time();prior['checkpoint_sha256']=sha(ck);prior['test745_opened']=False
    partial.write_text(json.dumps(prior,indent=2)+'\n')
    groups={}
    for arm in ('gt_depth_gt_rotation','gt_depth_gyro_rotation','learned_depth_gt_rotation','learned_depth_gyro_rotation'):
        rows=[w['arms'][arm] for w in prior['windows'] if w['arms'][arm].get('status')=='ok']
        groups[arm]={'attempted':len(prior['windows']),'success':len(rows),'coverage':len(rows)/max(len(prior['windows']),1)}
        for key in ('endpoint_norm_error_m','direction_error_deg','speed_equiv_error_mps'):
            vals=[r[key] for r in rows if key in r]
            groups[arm][key]={'median':float(np.median(vals)) if vals else None,'mean':float(np.mean(vals)) if vals else None}
    prior['summary']=groups;prior['source_hashes']={'prototype':sha(Path(__file__)),'depth_checkpoint':sha(ck)}
    run.write_text(json.dumps(prior,indent=2)+'\n')
    print(json.dumps({'status':prior['status'],'windows':len(prior['windows']),'summary':groups},indent=2))

if __name__=='__main__':main()
