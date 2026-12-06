"""score.py SYSTEM_DIR(out/<sys>) -> out/<sys>/scores.json. Per flight, causal & final, VIOBench-style unaligned ATE.
Estimate format: causal: idx t state imuinit mapid x y z qx qy qz qw (camera pose Twc in tracker world)
                 final : t x y z qx qy qz qw mapid
Variant A (viobench): est_k = inv(T_f0) T_k (relative to first valid estimated pose, no GT); leading frames identity; after first valid, lost frames hold last pose.
Variant B (gtmapped): est_k = T_gt0(f0) inv(T_f0) T_k, leading frames identity.
Windows: all 1200 frames, and frames>=90. Sim3 (Umeyama) ATE on A-filled estimates, diagnostic."""
import sys, json, os, numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
def q2R(q):
    x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def T_of(p,q):
    T=np.eye(4); T[:3,:3]=q2R(np.array(q)); T[:3,3]=p; return T
def umeyama(src,dst):
    ms,md=src.mean(0),dst.mean(0); s=src-ms; d=dst-md
    if np.allclose(s,0): return 1.0,np.eye(3),md-ms
    U,D,Vt=np.linalg.svd(d.T@s/len(src)); S=np.eye(3)
    if np.linalg.det(U)*np.linalg.det(Vt)<0: S[2,2]=-1
    R=U@S@Vt; var=(s**2).sum()/len(src); sc=(D*np.diag(S)).sum()/var; return sc,R,md-sc*R@ms
def score(valid,Tw,gt):  # valid bool[N], Tw list of 4x4 (tracker world), gt (N,7)
    N=len(gt); out={}
    idx=np.flatnonzero(valid)
    if len(idx)==0: return dict(first=None,nvalid=0)
    f0=idx[0]; Tgt=[T_of(g[:3],g[3:]) for g in gt]; inv0=np.linalg.inv(Tw[f0])
    for name,anchor in (('A',np.eye(4)),('B',Tgt[f0])):
        P=np.zeros((N,3)); last=np.zeros(3)
        for k in range(N):
            if k<f0: P[k]=0
            elif valid[k]: last=(anchor@inv0@Tw[k])[:3,3]; P[k]=last
            else: P[k]=last
        e=np.linalg.norm(P-gt[:,:3],axis=1)
        out['ate_'+name]=float(np.sqrt(np.mean(e**2))); out['ate90_'+name]=float(np.sqrt(np.mean(e[90:]**2)))
        # lost-after-init treated per above; also valid-only error
        out['ate_post_'+name]=float(np.sqrt(np.mean(e[f0:]**2))) if f0<N else None
        vv=np.flatnonzero(valid); out['ate_valid_'+name]=float(np.sqrt(np.mean(e[vv]**2)))
        if name=='A':
            sc,R,t=umeyama(P,gt[:,:3]); out['sim3']=float(np.sqrt(np.mean(np.sum((sc*(R@P.T).T+t-gt[:,:3])**2,axis=1)))); out['sim3_scale']=float(sc)
            out['nvalid']=int(valid.sum())
    out['first']=int(f0); return out
def load(sysdir):
    res={}
    for f in sorted(os.listdir(sysdir)):
        d=sysdir+'/'+f
        if not os.path.exists(d+'/DONE'): continue
        gt=np.loadtxt(C+'data/'+f+'/gt_rel.tum')[:,1:8]; N=len(gt); r={}
        c=np.loadtxt(d+'/run_causal.txt',ndmin=2)
        ok=np.isin(c[:,2],[2,3,5])&(c[:,3]==1)
        Tw=[T_of(c[i,5:8],c[i,8:12]) for i in range(len(c))]
        r['causal']=score(ok,Tw,gt)
        try: fl=np.loadtxt(d+'/run_final.txt',ndmin=2)
        except Exception: fl=np.zeros((0,9))
        if len(fl):
            t=np.loadtxt(C+'data/'+f+'/times.txt'); mp=fl[:,8]; best=np.bincount(mp.astype(int)).argmax(); fl=fl[mp==best]
            ii=np.searchsorted(t,fl[:,0]-1e-4); v=np.zeros(N,bool); Tf=[np.eye(4)]*N
            for row,i in zip(fl,ii):
                if i<N and abs(t[i]-row[0])<1e-3: v[i]=True; Tf[i]=T_of(row[1:4],row[4:8])
            r['final']=score(v,Tf,gt)
        else: r['final']=dict(first=None,nvalid=0)
        res[f]=r
    return res
if __name__=='__main__':
    r=load(sys.argv[1]); json.dump(r,open(sys.argv[1]+'/scores.json','w'),indent=0); print(len(r),'flights scored')
