"""prep.py zip out.npz : decode a train flight -> 80x60 + 64x48 gray, GT cam poses, per-keyframe sparse depth (KLT + GT-pose triangulation)."""
import sys,zipfile,json,io,numpy as np,cv2,os
from common import *
cv2.setNumThreads(1)
def run(zp,out):
    z=zipfile.ZipFile(zp); fid=os.path.basename(zp)[:-4]
    ep=json.loads(z.read(f'{fid}/episode.json'))['config']; cam=ep['camera']
    Tic=np.array(ep['imu']['T_imu_cam']).reshape(4,4); Rbc=Tic[:3,:3]; pbc=Tic[:3,3]
    ts=[int(l.split(',')[0]) for l in z.read(f'{fid}/mav0/cam0/data.csv').decode().splitlines()[1:]]
    g=np.array([[float(x) for x in l.split(',')] for l in z.read(f'{fid}/mav0/state_groundtruth_estimate0/data.csv').decode().splitlines()[1:]])
    gt=g[:,0]; N=len(ts); Rs=[];ps=[]
    for t in ts:
        i=min(max(np.searchsorted(gt,t)-1,0),len(gt)-2); a=(t-gt[i])/(gt[i+1]-gt[i]); p=g[i,1:4]*(1-a)+g[i+1,1:4]*a
        q0=g[i,[5,6,7,4]];q1=g[i+1,[5,6,7,4]]
        if q0@q1<0:q1=-q1
        q=q0*(1-a)+q1*a; R=q2m(q); Rs.append(R@Rbc); ps.append(p+R@pbc)
    Rs=np.array(Rs);ps=np.array(ps)  # cam->world
    names=sorted([n for n in z.namelist() if n.endswith('.png')],key=lambda s:int(s.split('/')[-1][:-4]))
    G=[];I80=[];I64=[]
    for n in names:
        g0=gray(z.read(n)); G.append(small(g0,320,240)); I80.append(small(g0,80,60)); I64.append(small(g0,64,48))
    fx,cx,cy=intr(320,240,cam['fx'],cam['cx'],cam['cy'])
    Kc=np.array([[fx,0,cx],[0,fx,cy],[0,0,1]])
    def proj_mat(i):  # world->cam
        R=Rs[i].T; t=-R@ps[i]; return Kc@np.hstack([R,t[:,None]]),R,t
    kfs=list(range(0,N,12)); pts={}
    for k in kfs:
        c=cv2.goodFeaturesToTrack(G[k],300,0.003,5)
        if c is None: continue
        c=c.reshape(-1,2).astype(np.float32); best=np.full(len(c),np.inf); Z=np.full(len(c),np.nan)
        for d in (-12,-6,6,12):
            j=k+d
            if j<0 or j>=N: continue
            c2,st,_=cv2.calcOpticalFlowPyrLK(G[k],G[j],c,None,winSize=(15,15),maxLevel=3)
            cb,st2,_=cv2.calcOpticalFlowPyrLK(G[j],G[k],c2,None,winSize=(15,15),maxLevel=3)
            ok=(st.ravel()==1)&(st2.ravel()==1)&(np.linalg.norm(cb-c,axis=1)<0.5)
            Pk,Rk,tk=proj_mat(k);Pj,Rj,tj=proj_mat(j)
            X=cv2.triangulatePoints(Pk,Pj,c.T.astype(np.float64),c2.T.astype(np.float64)); X=(X[:3]/X[3]).T
            Xk=(Rk@X.T).T+tk; Xj=(Rj@X.T).T+tj
            rk=np.linalg.norm((Kc@Xk.T).T[:,:2]/Xk[:,2:3]-c,axis=1); rj=np.linalg.norm((Kc@Xj.T).T[:,:2]/Xj[:,2:3]-c2,axis=1)
            base=np.linalg.norm(ps[k]-ps[j]); ray=np.linalg.norm(Xk,axis=1); par=base/np.maximum(ray,0.1)
            ok&=(Xk[:,2]>0.3)&(Xj[:,2]>0.1)&(Xk[:,2]<20)&(rk<1.5)&(rj<1.5)&(par>0.012)
            sc=rk+rj+0.5/np.maximum(par,1e-3)*0.1
            upd=ok&(sc<best); best[upd]=sc[upd]; Z[upd]=Xk[upd,2]
        m=np.isfinite(Z)
        pts[k]=np.concatenate([c[m]/4.0*1.0,Z[m,None]],1).astype(np.float32)  # u,v at 80x60 scale (320/4), z
    kk=np.array(sorted(pts),np.int32); cnt=np.array([len(pts[k]) for k in kk]); off=np.concatenate([[0],np.cumsum(cnt)])
    np.savez_compressed(out,I80=np.array(I80),I64=np.array(I64),R=Rs.astype(np.float32),p=ps.astype(np.float32),kf=kk,cnt=cnt,pts=np.concatenate([pts[k] for k in kk]),fx0=cam['fx'],cx0=cam['cx'],cy0=cam['cy'])
if __name__=='__main__': run(sys.argv[1],sys.argv[2])
