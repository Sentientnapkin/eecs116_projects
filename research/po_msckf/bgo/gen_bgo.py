import sys,struct,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
import gen_tab
from lib import *
P0='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/'
res=[]
for f in ALL:
    m,D=gen_tab.one(M+'pool61/'+f+'.zip'); N=len(D); bg=D[:,10:13].astype(float)
    cs=np.cumsum(np.vstack([np.zeros(3),bg]),0); k=100; lo=np.clip(np.arange(N)-k,0,N); hi=np.clip(np.arange(N)+k+1,0,N); s11=(cs[hi]-cs[lo])/(hi-lo)[:,None]
    tt=np.arange(N)/N; cub=np.stack([np.polyval(np.polyfit(tt,bg[:,i],3),tt) for i in range(3)],1)
    res.append((m['key'],N,s11.astype(np.float32),cub.astype(np.float32)))
for name,i in (('bgo_s11.bin',2),('bgo_cub.bin',3)):
    hdr=struct.pack('<i',len(res)); hl=4+len(res)*32; off=0; body=b''
    for r in res: hdr+=struct.pack('<3dii',*r[0],r[1],hl+off); off+=r[1]*12; body+=r[i].tobytes()
    open(P0+'bgo/'+name,'wb').write(hdr+body); print(name,len(hdr)+len(body))
