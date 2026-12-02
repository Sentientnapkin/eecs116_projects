import sys,time,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/h2_match_flow_viba/harness')
from common import *; from vba import *; from fe_klt import KLT
fl=Flight(sys.argv[1]); fe=KLT(); v=VBA(fl,fe,dict(reset=False)); v.prev_frame={}
G=fl.gt[:,1:4]; P,Rs=fl.sf80()
k=v.bootstrap(20); print('g',v.g,'bg',k.bg,'ba',k.ba)
Rg=quat2R(fl.gt[20,4:8])
for w in v.win: print(w.frame,'v',np.round(w.v,2),'perr',np.round(np.linalg.norm(w.p-G[w.frame]),3),'ratio v/gtv',np.round(np.linalg.norm(w.v),2))
gtv=(G[21]-G[19])/0.1; print('gt v20',gtv)
for f in range(25,400,25):
    t=time.time(); k=v.add_kf(f); print(f,'perr vba',round(np.linalg.norm(k.p-G[f]),3),'sf80',round(np.linalg.norm(P[f]-G[f]),3),'v',np.round(k.v,2),'gtv',np.round((G[f+1]-G[f-1])/0.1,2),'bg',np.round(k.bg,4),'ba',np.round(k.ba,3),'imu',np.round(v._stat['imu'][-1],1),'cost',round(v.cost,1),round(time.time()-t,2))

