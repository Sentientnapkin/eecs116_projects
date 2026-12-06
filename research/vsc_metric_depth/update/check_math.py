#!/usr/bin/env python3
"""Finite differences for log-Z row under right body rotation and translation, plus gauge."""
import numpy as np

def skew(v):
 x,y,z=v; return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
def rot(v):
 a=np.linalg.norm(v); K=skew(v); return np.eye(3)+np.sin(a)/a*K+(1-np.cos(a))/a**2*K@K if a else np.eye(3)
rng=np.random.default_rng(24); worst=0.; gauge=0.
for _ in range(200):
 R=rot(rng.normal(size=3)*.5); B=rot(rng.normal(size=3)*.4); p=rng.normal(size=3); lever=rng.normal(size=3)*.1
 pc=np.array([rng.normal(),rng.normal(),rng.uniform(1,10)]); f=p+R@(lever+B@pc)
 def fun(R,p,f): return np.log((B.T@(R.T@(f-p)-lever))[2])
 u=R.T@(f-p); jf=(R@B)[:,2]/pc[2]; jt=(B.T@skew(u))[2]/pc[2]; jp=-jf
 h=1e-6; num=[]
 for j in range(3):
  e=np.eye(3)[j]*h; num.append((fun(R@rot(e),p,f)-fun(R@rot(-e),p,f))/(2*h))
 for j in range(3):
  e=np.eye(3)[j]*h; num.append((fun(R,p+e,f)-fun(R,p-e,f))/(2*h))
 for j in range(3):
  e=np.eye(3)[j]*h; num.append((fun(R,p,f+e)-fun(R,p,f-e))/(2*h))
 worst=max(worst,np.max(np.abs(np.array(num)-np.r_[jt,jp,jf])))
 # Global translation and yaw leave relative geometry invariant.
 v=np.array([0.,0.,1.]); gauge=max(gauge,abs(jt@(R.T@v)+jp@np.cross(v,p)+jf@np.cross(v,f)),np.max(np.abs(jp+jf)))
print(f'finite_difference_max={worst:.3g} gauge_max={gauge:.3g}')
assert worst<1e-8 and gauge<1e-10
