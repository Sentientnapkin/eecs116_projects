#!/usr/bin/env python3
"""Finite differences for bridge's right clone-attitude perturbation and gauges."""
import numpy as np
def rot(v):
 t=np.linalg.norm(v)
 if t==0: return np.eye(3)
 x,y,z=v/t; K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
 return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*(K@K)
rng=np.random.default_rng(74); worst=0.;gauge=0.
for _ in range(100):
 R=rot(rng.normal(size=3));a=rng.normal(size=3);b=rng.normal(size=3);h=R.T@(b-a)
 S=np.array([[0,-h[2],h[1]],[h[2],0,-h[0]],[-h[1],h[0],0]])
 H=np.c_[S,-R.T,R.T];eps=1e-6;fd=np.zeros((3,9))
 for j in range(9):
  d=np.zeros(9);d[j]=eps
  def f(v):return (R@rot(v[:3])).T@(b+v[6:]-a-v[3:6])
  fd[:,j]=(f(d)-f(-d))/(2*eps)
 worst=max(worst,np.max(np.abs(fd-H)))
 for axis in np.eye(3):gauge=max(gauge,np.linalg.norm(H@np.r_[np.zeros(3),axis,axis]))
 world_yaw=np.array([0.,0.,1.]);gauge=max(gauge,np.linalg.norm(H@np.r_[R.T@world_yaw,np.cross(world_yaw,a),np.cross(world_yaw,b)]))
print(f'max finite difference error={worst:.3g}; max translation/yaw gauge residual={gauge:.3g}')
assert worst<1e-8 and gauge<1e-12
