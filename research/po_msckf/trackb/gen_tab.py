import sys,struct,glob,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from ekf import R2q
sys.path.insert(0,'.')
import b0
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/trackb/'
FR,PM,MINSEG,MAXSY=0.7,1.3,15,0.02
res=[]
for z in sorted(glob.glob(b0.R_+'m1_dpvo_micro/pool61/*.zip')+glob.glob(b0.P0+'poolwa/*.zip')):
    z=__import__('os').path.realpath(z); e=read_episode(z,frames='none'); key=e.imu_window(0)[0,1:4]; name=e.name
    d=np.load(P+f'out/{name}.npy',allow_pickle=True)[0]; N=e.num_frames
    trig=d['frac']>=FR and d['prom']>=PM
    # need rotation matrices: recompute from stored? rows store errors only -> re-derive Rk = Exp(eg) Rg.  store in out? use rows[:,6:9] if present
    res.append((key,N,name,trig,d))
def row(k,q,gl):
    b=b''
    for i in range(24):
        if i==0 and q is not None:
            q=np.asarray(q,float); q/=np.linalg.norm(q); q=q if q[3]>=0 else -q; b+=struct.pack('<h4h',k,*np.round(q*32767).astype(int))
        else: b+=struct.pack('<h4h',-1,0,0,0,0)
    return b+struct.pack('<B3x',gl)
def build(name,minseg=MINSEG,maxsy=MAXSY):
    hdr=struct.pack('<i',len(res)); hl=4+len(res)*32; off=0; body=b''; nv=0
    for key,N,nm,trig,d in res:
        a=d['rows']; mp={int(r[0]):r for r in a}; fb=b''
        for k in range(N):
            r=mp.get(k); good=trig and r is not None and np.isfinite(r[1]) and r[4]>=minseg and r[5]<=maxsy
            fb+=row(k,r[6:10] if good else None,0 if good else 1); nv+=good
        hdr+=struct.pack('<3dii',*key,N,hl+off); off+=len(fb); body+=fb
    open(P+name,'wb').write(hdr+body); print(name,len(hdr)+len(body),'valid rows',nv)
build('tabB2.bin')
