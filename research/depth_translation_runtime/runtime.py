#!/usr/bin/env python3
"""Sensor-only, causal depth/gyro/tracked-bearing relative translation."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
ADAPTER=ROOT/'research/stage3_depth_geometry_eval/stage2_adapter.py'


def _rotation(x,name):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(3,3) or not np.isfinite(a).all() or np.linalg.norm(a.T@a-np.eye(3))>1e-2 or abs(np.linalg.det(a)-1)>1e-2:
        raise ValueError(f'{name} must be a finite proper 3x3 rotation')
    return a


def _sample_depth(z,p):
    h,w=z.shape;x=p[:,0];y=p[:,1];inside=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
    xx=np.clip(x,0,w-1);yy=np.clip(y,0,h-1);x0=np.floor(xx).astype(int);y0=np.floor(yy).astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    v=np.stack([z[y0,x0],z[y0,x1],z[y1,x0],z[y1,x1]],axis=1);valid=inside&np.isfinite(v).all(axis=1)&(v>.1).all(axis=1)&(v<100).all(axis=1)
    dx=xx-x0;dy=yy-y0;depth=(1-dx)*(1-dy)*v[:,0]+dx*(1-dy)*v[:,1]+(1-dx)*dy*v[:,2]+dx*dy*v[:,3]
    return depth,valid


def _skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0]],float)


def solve_translation(xyz,rays,R,seed=0,iterations=180):
    """Map source camera points into destination: X2=R X1+t; no GT inputs."""
    n=len(xyz)
    if n<6:return None,{'status':'too_few_tracks','tracks':n}
    A=np.array([_skew(b) for b in rays]);q=np.array([-_skew(b)@(R@x) for b,x in zip(rays,xyz)]);rng=np.random.default_rng(seed);best=np.zeros(n,bool);count=0
    for _ in range(iterations):
        ids=rng.choice(n,3,replace=False)
        try:t=np.linalg.lstsq(A[ids].reshape(-1,3),q[ids].reshape(-1),rcond=None)[0]
        except np.linalg.LinAlgError:continue
        residual=np.linalg.norm(np.cross(rays,xyz@R.T+t),axis=1);mask=residual<.22
        if int(mask.sum())>count:best,count=mask,int(mask.sum())
    if count<6:return None,{'status':'no_consensus','tracks':n,'inliers':count}
    weight=best.astype(float)
    for _ in range(8):
        aw=A*np.sqrt(weight)[:,None,None];qw=q*np.sqrt(weight)[:,None];sv=np.linalg.svd(aw.reshape(-1,3),compute_uv=False)
        if sv[-1]<1e-7:return None,{'status':'rank_deficient','tracks':n,'inliers':count}
        t=np.linalg.lstsq(aw.reshape(-1,3),qw.reshape(-1),rcond=None)[0]
        residual=np.linalg.norm(np.cross(rays,xyz@R.T+t),axis=1);weight=np.where(residual<.18,1.,.18/np.maximum(residual,1e-9))*best
    residual=np.linalg.norm(np.cross(rays,xyz@R.T+t),axis=1);inlier=best&(residual<.22);count=int(inlier.sum());x2=xyz@R.T+t
    return t,{'status':'ok','tracks':n,'inliers':count,'inlier_fraction':count/n,'median_residual_m':float(np.median(residual[inlier])) if count else None,'cheiral_fraction':float(np.mean(x2[inlier,2]>0)) if count else 0.,'condition':float(sv[0]/sv[-1])}


def _track(a,b):
    p=cv2.goodFeaturesToTrack(a,maxCorners=350,qualityLevel=.012,minDistance=5,blockSize=5)
    if p is None:return np.empty((0,2)),np.empty((0,2)),0
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3,criteria=(3,30,.01))
    if q is None or s is None:return np.empty((0,2)),np.empty((0,2)),len(p)
    back,sb,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(21,21),maxLevel=3,criteria=(3,30,.01))
    if back is None or sb is None:return np.empty((0,2)),np.empty((0,2)),len(p)
    p=p[:,0].astype(float);q=q[:,0].astype(float);fb=np.linalg.norm(back[:,0]-p,axis=1);h,w=a.shape
    good=(s[:,0]>0)&(sb[:,0]>0)&np.isfinite(q).all(axis=1)&np.isfinite(fb)&(fb<1.2)&(q[:,0]>=1)&(q[:,0]<w-1)&(q[:,1]>=1)&(q[:,1]<h-1)
    return p[good],q[good],len(p)


class DepthTranslationRuntime:
    """Persistent checkpoint, non-overlapping windows, input timestamps in integer ns.

    R_ref_body is a gyro-integrated body-to-fixed-reference orientation. Tbc maps
    camera coordinates to body; its translation is camera origin in body meters.
    """
    def __init__(self,checkpoint=None,stage='expanded',interval_ns=500_000_000,max_gap_ns=1_000_000_000):
        if stage not in ('expanded','full'):raise ValueError('stage must be expanded or full')
        if not (0<interval_ns<=max_gap_ns):raise ValueError('invalid window intervals')
        self.interval_ns=int(interval_ns);self.max_gap_ns=int(max_gap_ns);self.anchor=None;self.last_ns=None
        self.checkpoint=Path(checkpoint) if checkpoint else ROOT/'research/stage2_depth_full/artifacts'/stage/'checkpoint_best.pt'
        spec=importlib.util.spec_from_file_location('runtime_depth_adapter',ADAPTER);self.adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.adapter)
        self.model,self.provenance=self.adapter.load(self.checkpoint)
        self.checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest();cv2.setNumThreads(1)
    def reset(self):self.anchor=None;self.last_ns=None
    def push(self,timestamp_ns,gray,K,R_ref_body,Tbc):
        if isinstance(timestamp_ns,(bool,np.bool_)) or not isinstance(timestamp_ns,(int,np.integer)):raise ValueError('timestamp_ns must be an integer')
        ts=int(timestamp_ns)
        if self.last_ns is not None and ts<=self.last_ns:raise ValueError('timestamps must strictly increase')
        im=np.asarray(gray);K=np.asarray(K,dtype=np.float64);Tbc=np.asarray(Tbc,dtype=np.float64);R=_rotation(R_ref_body,'R_ref_body')
        if im.shape!=(96,128) or im.dtype!=np.uint8:raise ValueError('gray must be uint8 96x128')
        if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]) or abs(np.linalg.det(K))<1e-8:raise ValueError('invalid camera matrix')
        if Tbc.shape!=(4,4) or not np.isfinite(Tbc).all() or not np.allclose(Tbc[3],[0,0,0,1]):raise ValueError('invalid Tbc')
        _rotation(Tbc[:3,:3],'Tbc rotation')
        current={'timestamp_ns':ts,'gray':im.copy(),'K':K.copy(),'R':R.copy(),'Tbc':Tbc.copy()}
        if self.anchor is None:self.anchor=current;self.last_ns=ts;return None
        a=self.anchor
        if not np.allclose(K,a['K'],atol=1e-8,rtol=1e-8) or not np.allclose(Tbc,a['Tbc'],atol=1e-8,rtol=1e-8):raise ValueError('camera intrinsics and extrinsics must remain fixed within a window')
        dt=ts-a['timestamp_ns']
        if dt<self.interval_ns:self.last_ns=ts;return None
        # On a gap, reset without combining distant images; next window starts now.
        if dt>self.max_gap_ns:
            self.anchor=current;self.last_ns=ts
            return {'valid':False,'reason':'window_gap','start_timestamp_ns':a['timestamp_ns'],'end_timestamp_ns':ts,'dt_ns':dt}
        result=self._estimate(a,current);self.anchor=current;self.last_ns=ts;return result
    def _estimate(self,a,b):
        ts0=a['timestamp_ns'];ts1=b['timestamp_ns'];dt=ts1-ts0;result={'valid':False,'reason':None,'start_timestamp_ns':ts0,'end_timestamp_ns':ts1,'dt_ns':dt,'frame':'body_at_start','checkpoint_sha256':self.checkpoint_sha256}
        p,q,detected=_track(a['gray'],b['gray']);result['detected']=detected;result['tracked']=len(p)
        if len(p)<6:result['reason']='too_few_tracks';return result
        depth=self.adapter.predict(self.model,a['gray'],a['K']);z,valid=_sample_depth(depth,p);ii=np.flatnonzero(valid);result['depth_valid_tracks']=len(ii)
        Ki=np.linalg.inv(a['K']);b1=np.c_[p[ii],np.ones(len(ii))]@Ki.T;b2=np.c_[q[ii],np.ones(len(ii))]@Ki.T;Rbc=a['Tbc'][:3,:3];rbc=a['Tbc'][:3,3];body_1_from_0=b['R'].T@a['R'];R21=Rbc.T@body_1_from_0@Rbc
        seed=int.from_bytes(hashlib.sha256(f'{ts0}:{ts1}'.encode()).digest()[:4],'little');t,diag=solve_translation(b1*z[ii,None],b2,R21,seed);result['geometry']=diag
        if t is None:result['reason']=diag['status'];return result
        lever=body_1_from_0.T@rbc-rbc;d=Rbc@(-R21.T@t)-lever;result['displacement_body_start_m']=d.tolist();result['lever_arm_change_body_start_m']=lever.tolist()
        # Conservative geometric gates only; these are not calibrated uncertainty.
        if diag['inliers']<6 or diag['inlier_fraction']<.25:reason='weak_consensus'
        elif diag['cheiral_fraction']<.9:reason='cheirality'
        elif not np.isfinite(diag['condition']) or diag['condition']>1000:reason='ill_conditioned'
        elif not np.isfinite(d).all():reason='nonfinite_translation'
        else:reason=None
        result['reason']=reason;result['valid']=reason is None
        return result
