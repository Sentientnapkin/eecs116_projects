"""gen_tab.py WINDIR OUT.bin : M1-Y side table from a dpvo_win dir (same format as m1_dpvo_micro/dpvo_win)."""
import sys,struct,os,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/yr')
from viobench.tools.datasets.storage import read_episode
import ekf
from ekf import *
import gen_ytab as G
win=sys.argv[1].rstrip('/')+'/'; out=sys.argv[2]
def load2(f):
    S=ekf.load.__wrapped__(f) if hasattr(ekf.load,'__wrapped__') else None
    m=json.load(open(C+f'data/{f}/meta.json')); Rbc=np.array(m['T_body_cam'])[:3,:3]
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=','); t=I[:,0]*1e-9
    return dict(t=t,w=I[:,1:4]@Rbc,a=I[:,4:7]@Rbc,T=np.loadtxt(C+f'data/{f}/times.txt'),W=np.load(win+f+'.npy'))
NS=24; res=[]
for f in ALL:
    z=C+'../p0b_forest_oracle/pool/'+f+'.zip'
    if not os.path.exists(z): z=R+'final_accum/pools/val90/'+f+'.zip'
    e=read_episode(z,frames='none'); key=e.imu_window(0)[0,1:4]
    S=load2(f); W=S['W']; N=len(W); dp=b''; last_gl=-100
    for k in range(N):
        P=win_poses(W[k]); fr=sorted(P)[-NS:]
        slots=[(j,R2q(P[j][0])) for j in fr]
        if len(fr)>=2 and fr[-1]==k:
            a,b_=fr[-2],fr[-1]; dR,_,_,_=preint(S,a,b_); rel=P[a][0].T@P[b_][0]
            if np.linalg.norm(Log(dR.T@rel))>0.012*(b_-a): last_gl=k
        dp+=G.pack_frame(slots if len(fr) else [],1 if k-last_gl<=20 else 0)
    res.append((key,N,dp))
hl=4+len(res)*32; hdr=struct.pack('<i',len(res)); off=0; body=b''
for key,N,dp in res: hdr+=struct.pack('<3dii',*key,N,hl+off); off+=len(dp); body+=dp
open(out,'wb').write(hdr+body); print(out,len(hdr)+len(body))
