#!/usr/bin/env python3
"""Synthetic finite-displacement frame/Jacobian checks; no flight inputs."""
import json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent/'geometry_check.json'
def skew(v):
 x,y,z=v; return np.array([[0,-z,y],[z,0,-x],[-y,x,0.]])
def exp(phi):
 t=np.linalg.norm(phi); K=skew(phi)
 if t<1e-10:return np.eye(3)+K+0.5*K@K
 return np.eye(3)+np.sin(t)/t*K+(1-np.cos(t))/t**2*(K@K)
def quat_R(q):
 q=np.asarray(q,dtype=float); q/=np.linalg.norm(q);x,y,z,w=q
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                  [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                  [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def hfun(Ra,pa,pb):return Ra.T@(pb-pa)
def main():
 rng=np.random.default_rng(116); maxerr=0.;samples=256;eps=1e-6
 for _ in range(samples):
  q=rng.normal(size=4); Ra=quat_R(q); pa=rng.normal(size=3);pb=rng.normal(size=3);h=hfun(Ra,pa,pb)
  H=np.concatenate([skew(h),-Ra.T,Ra.T,np.zeros((3,3))],axis=1)
  fd=np.zeros_like(H)
  for j in range(12):
   d=np.zeros(12);d[j]=eps
   Rp=Ra@exp(d[0:3]); Rm=Ra@exp(-d[0:3])
   hp=hfun(Rp,pa+d[3:6],pb+d[6:9]);hm=hfun(Rm,pa-d[3:6],pb-d[6:9])
   fd[:,j]=(hp-hm)/(2*eps)
  maxerr=max(maxerr,float(np.max(np.abs(fd-H))))
  # Synthetic frame identities at 20 Hz, fixed K=10 raw-frame interval.
  frame_k=int(rng.integers(10,1200)//10*10); t0=(frame_k-10)*.05;t1=frame_k*.05
  assert abs((t1-t0)-.5)<1e-12
  z=hfun(Ra,pa,pb);reconstructed=pa+Ra@z
  assert np.allclose(reconstructed,pb,atol=1e-12)
 # Covariance smoke: retain both endpoint cross-covariances in H P H^T.
 A=rng.normal(size=(12,12));P=A@A.T+np.eye(12)*1e-4;S=H@P@H.T
 P0=P.copy();P0[:3,3:]=0;P0[3:,:3]=0;P0[:3,6:9]=0;P0[6:9,:3]=0;P0[3:6,6:9]=0;P0[6:9,3:6]=0
 cross=float(np.linalg.norm(S-H@P0@H.T))
 out={'status':'pass' if maxerr<2e-8 and cross>1e-8 else 'fail','samples':samples,'max_abs_jacobian_error':maxerr,
      'finite_measurement':'h = R_reference.T @ (p_current - p_reference)','derivative_blocks':['right_dtheta_reference = skew(h)','dp_reference_world = -R_reference.T','dp_current_world = +R_reference.T','current_orientation = zero'],
      'declared_schedule':'20 Hz camera rows; event at raw frame k=10,20,...; exact pair (k-10,k), 0.5 s; no nearest-age substitution',
      'synthetic_round_trip_max_abs_m':float(np.max(np.abs(reconstructed-pb))),'cross_covariance_effect_frobenius':cross,
      'update_note':'EKF update must apply H over the full joint covariance, retaining reference/current clone cross-covariance.'}
 OUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
