#!/usr/bin/env python3
"""Monte Carlo NIS/NEES test for the same causal AR(1) differencing operation."""
import json,math
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
cal=json.loads((p/'calibration_synthetic.json').read_text())['calibration'];rho=cal['rho'];s=cal['sigma'];rng=np.random.default_rng(76642);N=30000; steps=30
# static 3D state with varying full-rank observation matrices; known Gaussian prior.
x=rng.normal(size=(N,3));est=np.zeros_like(x);P=np.eye(3);e=rng.normal(scale=s,size=(N,3));prevH=None;prevz=None;nis=[];nees=[]
for k in range(steps):
 A=np.array([[1,.25*np.sin(.3*k),0],[0,1,.2*np.cos(.2*k)],[.15*np.sin(.4*k),0,1]])
 if k:e=rho*e+rng.normal(scale=s*math.sqrt(1-rho*rho),size=(N,3))
 z=x@A.T+e
 H=A if k==0 else A-rho*prevH
 zz=z if k==0 else z-rho*prevz
 R=np.eye(3)*s*s*(1 if k==0 else 1-rho*rho)
 S=H@P@H.T+R; K=P@H.T@np.linalg.inv(S);innovation=zz-est@H.T
 nis.extend(np.einsum('bi,ij,bj->b',innovation,np.linalg.inv(S),innovation).tolist())
 est+=innovation@K.T; P=(np.eye(3)-K@H)@P@(np.eye(3)-K@H).T+K@R@K.T
 d=x-est;nees.extend(np.einsum('bi,ij,bj->b',d,np.linalg.inv(P),d).tolist());prevH=A;prevz=z.copy()
out={'replicates':N,'steps':steps,'nis_mean':float(np.mean(nis)),'nees_mean':float(np.mean(nees)),'nis_above_95_fraction':float(np.mean(np.array(nis)>7.8147279)),'expected_mean':3,'expected_above_95_fraction':.05,'passed':bool(abs(np.mean(nis)-3)<.025 and abs(np.mean(nees)-3)<.04 and abs(np.mean(np.array(nis)>7.8147279)-.05)<.003)}
(p/'synthetic_filter.json').write_text(json.dumps(out,indent=2)+'\n');print(out);assert out['passed']
