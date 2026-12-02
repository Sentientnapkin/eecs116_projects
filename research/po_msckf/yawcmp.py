"""yawcmp.py TAG...: mean |yaw err| (deg) at 30/60s on w13 for pool61 builds (po_TAG_r{0,1,2}), vs DPVO + g38 (step0)"""
import sys,glob,numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from lib import *
from ekf import q2R,Log,win_poses,load
GE='/data/backups/rganapa/Sebastian/gen3/evals/'
def up(f):
    import json
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=',')[:20,4:7]; Rbc=np.array(json.load(open(C+f'data/{f}/meta.json'))['T_body_cam'])[:3,:3]
    g=I.mean(0)@Rbc; return g/np.linalg.norm(g)
def yaw_at(E,G,u,k): return abs(u@Log(q2R(E[k,3:7])@q2R(G[k,3:7]).T))
for tag in sys.argv[1:]:
    r={30:[],60:[]}
    for f in FL['w13']:
        G=gt(f); u=up(f)
        for rep in range(3):
            p=glob.glob(GE+f'po_{tag}_r{rep}/pool61/*/{f}/report/logs/*/estimate.tum')[0]; E=np.loadtxt(p)[:,1:8]
            for t in r: 
                k=min(int(t/0.05)-1,len(E)-1); r[t].append(np.degrees(np.mean([yaw_at(E,G,u,j) for j in range(max(0,k-10),k+1)])))
    print(tag,'w13 mean |yaw| deg @30s %.2f @60s %.2f'%(np.mean(r[30]),np.mean(r[60])))
# DPVO
d={30:[],60:[]}
for f in FL['w13']:
    G=gt(f);u=up(f);S=load(f);W=S['W']
    for t in d:
        k=min(int(t/0.05)-1,len(W)-1); v=[]
        for j in range(k-10,k+1):
            P=win_poses(W[j]); 
            if j in P: v.append(abs(u@Log(P[j][0]@q2R(G[j,3:7]).T)))
        if v: d[t].append(np.degrees(np.mean(v)))
print('DPVO w13 @30s %.2f @60s %.2f'%(np.mean(d[30]),np.mean(d[60])))
