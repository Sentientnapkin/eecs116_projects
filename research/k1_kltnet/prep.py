"""prep.py SPLIT [idx] : per-flight cache 320x240 gray + GT cam poses + GT-triangulated landmarks at keyframes. never touches raw/test."""
import sys,os,glob,json,numpy as np,cv2
cv2.setNumThreads(1)
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import poses_to_matrices
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
C='/data/backups/rganapa/Sebastian/tmp/k1cache/'
def flights(split):
    V=sorted(glob.glob(P+'final_accum/pools/val749_p2a/*.zip'));v90=sorted(glob.glob(P+'final_accum/pools/val90/*.zip'));pb=sorted(glob.glob(P+'p0b_forest_oracle/pool/*.zip'))
    n=lambda l:{os.path.basename(x) for x in l}
    tw=json.load(open(P+'room_rpe_forensics/fate_groups.json'))
    twz=[z for z in V+sorted(glob.glob(P+'room_rpe_forensics/pool_fate/*.zip')) if os.path.basename(z)[:-4] in tw]
    d={};[d.setdefault(os.path.basename(z),z) for z in twz];twz=sorted(d.values())
    ex=n(v90)|n(pb)|n(twz)
    if split=='train':
        t=[z for z in V if os.path.basename(z) not in ex]
        rng=np.random.RandomState(0);out=[]
        for s,k in (('-fo-',50),('-wa-',50),('-ro-',40)):
            c=[z for z in t if s in z];out+=[c[i] for i in sorted(rng.choice(len(c),k,replace=False))]
        return out
    if split=='val90': return [z for z in v90 if '-ro-' not in z]
    if split=='val90ro': return [z for z in v90 if '-ro-' in z and os.path.basename(z)[:-4] not in tw]
    if split=='p0b': return [z for z in pb if os.path.basename(z) not in n(v90)]
    if split=='twin': return twz
def one(a):
    z,out=a
    if os.path.exists(out+'.npz'): return
    e=read_episode(z,frames='memory');N=len(e.frame_times)
    G=np.empty((N,240,320),np.uint8)
    for i in range(N): G[i]=cv2.resize(cv2.cvtColor(np.asarray(e.frames[i]),cv2.COLOR_RGB2GRAY),(320,240),interpolation=cv2.INTER_AREA)
    T=poses_to_matrices(e.camera_poses_world());R=T[:,:3,:3];p=T[:,:3,3]
    cam=e.config['camera'];fx=cam['fx']/2.0;cx=(cam['cx']+0.5)/2-0.5;cy=(cam['cy']+0.5)/2-0.5
    K=np.array([[fx,0,cx],[0,fx,cy],[0,0,1.]])
    def PM(i):
        Rc=R[i].T;t=-Rc@p[i];return K@np.hstack([Rc,t[:,None]]),Rc,t
    kfs=[];pts=[];kid=[]
    for k in range(0,N,20):
        c=cv2.goodFeaturesToTrack(G[k],250,0.005,6)
        if c is None: continue
        c=c.reshape(-1,2).astype(np.float32);best=np.full(len(c),np.inf);Z=np.full(len(c),np.nan)
        for d in (-24,-12,-6,6,12,24,36):
            j=k+d
            if j<0 or j>=N: continue
            c2,st,_=cv2.calcOpticalFlowPyrLK(G[k],G[j],c,None,winSize=(21,21),maxLevel=3)
            cb,st2,_=cv2.calcOpticalFlowPyrLK(G[j],G[k],c2,None,winSize=(21,21),maxLevel=3)
            ok=(st.ravel()==1)&(st2.ravel()==1)&(np.linalg.norm(cb-c,axis=1)<0.4)
            Pk,Rk,tk=PM(k);Pj,Rj,tj=PM(j)
            X=cv2.triangulatePoints(Pk,Pj,c.T.astype(np.float64),c2.T.astype(np.float64));X=(X[:3]/X[3]).T
            Xk=(Rk@X.T).T+tk;Xj=(Rj@X.T).T+tj
            ok&=(Xk[:,2]>0.3)&(Xj[:,2]>0.1)&(Xk[:,2]<80)
            rk=np.linalg.norm((K@Xk.T).T[:,:2]/np.maximum(Xk[:,2:3],1e-6)-c,axis=1);rj=np.linalg.norm((K@Xj.T).T[:,:2]/np.maximum(Xj[:,2:3],1e-6)-c2,axis=1)
            base=np.linalg.norm(p[k]-p[j]);par=base/np.maximum(Xk[:,2],0.1)
            ok&=(rk<0.8)&(rj<0.8)&(par>0.01)
            sc=rk+rj+0.01/np.maximum(par,1e-4)
            u=ok&(sc<best);best[u]=sc[u];Z[u]=Xk[u,2]
        m=np.isfinite(Z)
        pts.append(np.concatenate([c[m],Z[m,None]],1));kid.append(np.full(m.sum(),k))
    pts=np.concatenate(pts).astype(np.float32);kid=np.concatenate(kid).astype(np.int32)
    np.save(out+'.G.npy',G)
    np.savez(out+'.tmp.npz',R=R.astype(np.float32),p=p.astype(np.float32),K=K,pts=pts,kid=kid,name=e.name)
    os.rename(out+'.tmp.npz',out+'.npz')
if __name__=='__main__':
    if sys.argv[1]=='one': one((sys.argv[2],sys.argv[3]))
    else:
        for z in flights(sys.argv[1]):
            print(z,C+sys.argv[1]+'/'+os.path.basename(z)[:-4])
