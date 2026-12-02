"""gen_tab.py TAG [glitch_thr] : yr side table (M1-Y layout) from out/TAG/*.npz (per frame: slot0 = frame k, camera orientation c2w rel. frame 0). Flights without npz are absent (YR no-op)."""
import sys,struct,glob,os,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
import dso
tag=sys.argv[1]; thr=float(sys.argv[2]) if len(sys.argv)>2 else 0.03
D=dso.R_+'dso_orient/'
def pack(k,q,gl):
    b=struct.pack('<h4h',k,*np.round(q/np.linalg.norm(q)*32767).astype(int))
    for i in range(23): b+=struct.pack('<h4h',-1,0,0,0,0)
    return b+struct.pack('<B3x',gl)
res=[]
for p in sorted(glob.glob(D+f'out/{tag}/*.npz')):
    f=os.path.basename(p)[:-4]; d=np.load(p); R=d['R']; hl=d['hl']; N=len(R)
    z=dso.R_+'m1_dpvo_micro/pool61/'+f+'.zip'
    e=read_episode(z,frames='none'); key=e.imu_window(0)[0,1:4]
    body=b''; last=-100
    for k in range(N):
        if hl[k]>thr: last=k
        gl=1 if k-last<=20 else 0
        q=dso.R2q(R[k]); q=q if q[3]>=0 else -q
        body+=pack(k,q,gl)
    res.append((key,N,body))
hdr=struct.pack('<i',len(res)); hl_=4+len(res)*32; off=0; blob=b''
for key,N,body in res: hdr+=struct.pack('<3dii',*key,N,hl_+off); off+=len(body); blob+=body
open(D+f'tabs/{tag}.bin','wb').write(hdr+blob); print(tag,len(res),'flights',len(hdr+blob))
