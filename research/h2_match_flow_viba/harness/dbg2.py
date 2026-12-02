import sys,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/h2_match_flow_viba/harness')
from common import *; from vba import *; from fe_klt import KLT
fl=Flight('s3v3va-fo-9300451');G=fl.gt[:,1:4];Rg=np.stack([quat2R(q) for q in fl.gt[:,4:8]]);fl.sf=(G,Rg)
v=VBA(fl,KLT(),dict(reset=False,win=100));v.prev_frame={};v.bootstrap(20)
for f in range(25,56,5): v.add_kf(f)
H,b,c,B=v._build(v.win,v.g);print('solution cost',c,v._stat['ci'],v._stat['ce'])
gt=[k.copy() for k in v.win]
for k in gt:
    f=k.frame;k.R=Rg[f].copy();k.p=G[f].copy();k.v=(G[f+1]-G[f-1])/0.1
H,b,c,B=v._build(gt,v.g);print('gt-state cost',c,v._stat['ci'],v._stat['ce'])
for k,w in zip(v.win,gt): print(k.frame,'p err',np.round(np.linalg.norm(k.p-w.p),3),'v err',np.round(k.v-w.v,2),'rot err deg',np.round(np.degrees(np.linalg.norm(log_so3(k.R.T@w.R))),2))
