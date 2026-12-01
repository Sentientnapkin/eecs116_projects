#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np
rng=np.random.default_rng(13579); n=20000; steps=30
# x=[two 3D positions, persistent bias], relative measurements; gauge is common translation.
P=np.diag([1.]*6+[.04]*3); truth=rng.multivariate_normal(np.zeros(9),P,n); est=np.zeros_like(truth)
H=np.hstack([-np.eye(3),np.eye(3),np.eye(3)]); R=.02*np.eye(3); gauge=np.vstack([np.eye(3),np.eye(3),np.zeros((3,3))]); assert np.max(np.abs(H@gauge))==0
nis=[];nees=[]
for k in range(steps):
 z=truth@H.T+rng.normal(0,np.sqrt(.02),(n,3)); S=H@P@H.T+R; Si=np.linalg.inv(S); K=P@H.T@Si; e=z-est@H.T
 nis.append(np.mean(np.einsum('ni,ij,nj->n',e,Si,e)));est+=e@K.T; J=np.eye(9)-K@H;P=J@P@J.T+K@R@K.T
 d=truth-est;nees.append(np.mean(np.einsum('ni,ij,nj->n',d,np.linalg.inv(P),d)))
assert abs(np.mean(nis)-3)<.035 and abs(np.mean(nees)-9)<.12
# Information added by the factor leaves global translation unchanged.
assert np.max(np.abs((H.T@np.linalg.inv(R)@H)@gauge))<1e-12
# Global yaw: both positions rotate and clone orientation receives a right perturbation.
theta=.47; rot=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
p0=np.array([.5,-.3,.9]); p1=np.array([1.2,.7,1.1]); axis=np.array([0.,0.,1.]); h=rot.T@(p1-p0)
skew=lambda v: np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
yaw=skew(h)@(rot.T@axis)+rot.T@(np.cross(axis,p1)-np.cross(axis,p0))
assert np.linalg.norm(yaw)<1e-12
out={'yaw_gauge_max':float(np.max(np.abs(yaw))), 'replicates':n,'steps':steps,'mean_nis':float(np.mean(nis)),'expected_nis':3,'mean_nees':float(np.mean(nees)),'expected_nees':9,'gauge_information_max':float(np.max(np.abs((H.T@np.linalg.inv(R)@H)@gauge))),'passed':True}
Path(__file__).with_name('synthetic.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
