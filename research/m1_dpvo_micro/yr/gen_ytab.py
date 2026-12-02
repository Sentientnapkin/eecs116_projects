"""gen_ytab.py : side tables for yaw/rotation replay. yr_dpvo.bin (causal DPVO window camera orientations + glitch flag) and yr_gt.bin (GT camera orientations, same layout).
Layout: int32 nflights; per flight double key[3] (first IMU row accel of window 0), int32 N, int32 byte offset; per frame: 24 slots {int16 frame, int16 q[4] xyzw*32767 (c2w, world=cam0)} (frame=-1 absent), uint8 glitch, uint8 pad[3]."""
import sys,struct,glob,os,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from ekf import *
Y=M+'yr/'; NS=24
def pack_frame(slots,gl):
    b=b''
    for i in range(NS):
        if i<len(slots): j,q=slots[i]; q=q/np.linalg.norm(q); q=q if q[3]>=0 else -q; b+=struct.pack('<h4h',int(j),*np.round(q*32767).astype(int))
        else: b+=struct.pack('<h4h',-1,0,0,0,0)
    return b+struct.pack('<B3x',gl)
def one(f):
    z=C+'../p0b_forest_oracle/pool/'+f+'.zip'
    if not os.path.exists(z): z=R+'final_accum/pools/val90/'+f+'.zip'
    e=read_episode(z,frames='none'); key=e.imu_window(0)[0,1:4]
    S=load(f); W=S['W']; N=len(W); G=gt(f)
    dp=b''; gb=b''; last_gl=-100; prevq=None
    for k in range(N):
        P=win_poses(W[k]); fr=sorted(P)[-NS:]
        slots=[(j,R2q(P[j][0])) for j in fr]
        gl=0
        if len(fr)>=2 and fr[-1]==k:
            a,b_=fr[-2],fr[-1]; dR,_,_,_=preint(S,a,b_)   # gyro rotation in cam a frame (bg=0)
            rel=P[a][0].T@P[b_][0]; ang=np.linalg.norm(Log(dR.T@rel))
            if ang>0.012*(b_-a): last_gl=k
        gl=1 if k-last_gl<=20 else 0
        if not len(fr): slots=[]
        dp+=pack_frame(slots,gl)
        sl=[(j,G[j,3:7]) for j in range(max(0,k-NS+1),k+1)]
        gb+=pack_frame(sl,0)
    return key,N,dp,gb
if __name__=='__main__':
    from multiprocessing import Pool
    fl=ALL
    import subprocess
    res=[]
    for f in fl: res.append(one(f)); 
    for name,idx in (('yr_dpvo.bin',2),('yr_gt.bin',3)):
        hdr=struct.pack('<i',len(fl)); off=0; body=b''
        hl=4+len(fl)*(24+8)
        for (key,N,dp,gb) in res:
            d=(dp,gb)[idx-2]; hdr+=struct.pack('<3dii',*key,N,hl+off); off+=len(d); body+=d
        open(Y+name,'wb').write(hdr+body); print(name,len(hdr)+len(body))
