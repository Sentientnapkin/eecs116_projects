"""prep.py SPLIT : build per-flight cache (64x48 gray frames, cumulative gyro-corrected cam rotation, GT cam rotation, fx).
SPLIT: train (val749_p2a minus val90 minus p0b pool) | val90 | p0b. Output CACHE/SPLIT/ID.npz. Never touches raw/test."""
import sys,os,glob,json
import numpy as np,cv2
cv2.setNumThreads(1)
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from multiprocessing import Pool
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import poses_to_matrices,rotation_vectors
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
CACHE='/data/backups/rganapa/Sebastian/tmp/l1cache/'
def so3(v):
    th=np.linalg.norm(v,axis=-1,keepdims=True);a=v/np.maximum(th,1e-12);K=np.zeros(v.shape[:-1]+(3,3))
    K[...,0,1]=-a[...,2];K[...,0,2]=a[...,1];K[...,1,0]=a[...,2];K[...,1,2]=-a[...,0];K[...,2,0]=-a[...,1];K[...,2,1]=a[...,0]
    s=np.sin(th)[...,None];c=np.cos(th)[...,None]
    return np.eye(3)+s*K+(1-c)*(K@K)
def one(a):
    z,out=a
    if os.path.exists(out): return out
    e=read_episode(z,frames='memory');N=len(e.frame_times);ft=e.frame_times
    G=np.empty((N,48,64),np.uint8)
    for i in range(N):
        g=cv2.cvtColor(np.asarray(e.frames[i]),cv2.COLOR_RGB2GRAY);G[i]=cv2.resize(g,(64,48),interpolation=cv2.INTER_AREA)
    Twc=poses_to_matrices(e.camera_poses_world());Rwc=Twc[:,:3,:3];Rbc=np.asarray(e.T_body_camera)[:3,:3]
    imu=e.imu;ti=imu[:,0];w=imu[:,4:7]
    # cumulative integral of gyro (ZOH), evaluated at frame times
    dt=np.diff(ti);C=np.vstack([np.zeros(3),np.cumsum(w[:-1]*dt[:,None],0)])
    Cf=np.stack([np.interp(ft,ti,C[:,k]) for k in range(3)],1);dth=np.diff(Cf,axis=0)  # body frame increments
    # true body increment (via GT cam rot): R_cc_rel = Rwc_i^T Rwc_{i+1}; body rel = Rbc R_cc Rbc^T
    Rrel=np.swapaxes(Rwc[:-1],1,2)@Rwc[1:];Rb=Rbc@Rrel@Rbc.T;th_true=rotation_vectors(Rb)
    dts=np.diff(ft);res=(dth-th_true)/dts[:,None]  # rad/s gyro error per interval (bias + noise)
    cs=np.vstack([np.zeros(3),np.cumsum(res*dts[:,None],0)]);tc=np.concatenate([[ft[0]],ft[1:]])
    lo=np.searchsorted(ft,ft-1.0);hi=np.minimum(np.searchsorted(ft,ft+1.0),N-1)
    bg=(cs[hi]-cs[lo])/np.maximum(ft[hi]-ft[lo],1e-6)[:,None]   # +-1s LS bias (rad/s, body)
    bgi=bg[:-1]
    inc=so3(dth-bgi*dts[:,None])  # bias-corrected body incs
    incc=Rbc.T@inc@Rbc  # body->cam conj: cam-frame rotation increments
    Rg=np.empty((N,3,3));Rg[0]=np.eye(3)
    for i in range(N-1): Rg[i+1]=Rg[i]@incc[i]
    # express Rg in world-aligned manner: Rg_abs = Rwc[0]@Rg so R_gyro_rel = Rg[t-k]^T Rg[t] directly
    cfg=e.config['camera'];fx=cfg['fx']*64/640.
    # gyro-only natural error stats over 20-frame windows
    k=20;Eg=rotation_vectors(np.swapaxes(Rg[:-k]@0+0,1,2)) if False else None
    np.savez(out+'.tmp.npz',G=G,Rg=Rg.astype(np.float32),Rwc=Rwc.astype(np.float32),fx=np.float32(fx),fov=np.float32(cfg['horizontal_fov_degrees']),
             bgnorm=np.float32(np.linalg.norm(bg,axis=1).mean()),name=e.name)
    os.replace(out+'.tmp.npz',out);return out
def lists(split):
    V=sorted(glob.glob(P+'final_accum/pools/val749_p2a/*.zip'));v90={os.path.basename(x) for x in glob.glob(P+'final_accum/pools/val90/*.zip')}
    pb={os.path.basename(x) for x in glob.glob(P+'p0b_forest_oracle/pool/*.zip')}
    if split=='train': return [z for z in V if os.path.basename(z) not in v90|pb]
    if split=='val90': return sorted(glob.glob(P+'final_accum/pools/val90/*.zip'))
    if split=='p0b': return sorted(glob.glob(P+'p0b_forest_oracle/pool/*.zip'))
if __name__=='__main__' and sys.argv[1]=='one':
    print(one((sys.argv[2],sys.argv[3])))
elif __name__=='__main__':
    split=sys.argv[1];nw=int(sys.argv[2]) if len(sys.argv)>2 else 28
    d=CACHE+split+'/';os.makedirs(d,exist_ok=True)
    jobs=[(z,d+os.path.basename(z)[:-4]+'.npz') for z in lists(split)];print(split,len(jobs),flush=True)
    if nw==0:  # list mode for xargs
        for z,o in jobs:print(z,o)
    else:
        for z,o in jobs[:nw] if False else []:pass
