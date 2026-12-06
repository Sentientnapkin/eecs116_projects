"""Track B v0: frame-0 Manhattan frame (up from gravity + yaw from line normals, accumulated over first frames using g38 prior rotations),
then per-frame absolute rotation refinement vs that frame (GN on line-plane residuals, MAP with 26 mrad prior). Offline vs GT.
usage: b0.py [nproc]  -> trackb/b0_res.npy"""
import sys,os,glob,json,numpy as np,cv2
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
from ekf import q2R,Log,Exp,R2q
R_='/data/backups/rganapa/Sebastian/eecs116_projects/research/'; GE='/data/backups/rganapa/Sebastian/gen3/evals/'; P0=R_+'po_msckf/'
EV=4; NSEG_MIN=25; SIG_N=0.006; PRIOR=0.026; N0=40   # frame-0 accumulation frames
def flights():
    fl=[]
    for z in sorted(glob.glob(R_+'m1_dpvo_micro/pool61/*.zip')+glob.glob(P0+'poolwa/*.zip')): fl.append(os.path.realpath(z))
    return fl
def est_path(name):
    for pat in (f'm1_g38_r0/pool61/*/{name}/report/logs/*/estimate.tum',f'po_wa_g38/poolwa/*/{name}/report/logs/*/estimate.tum'):
        p=glob.glob(GE+pat)
        if p: return p[0]
def segs(g,K):
    lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    L=lsd.detect(g)[0]
    if L is None: return np.zeros((0,3)),np.zeros(0)
    L=L.reshape(-1,4); ln=np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]); L=L[ln>=NSEG_MIN]; ln=ln[ln>=NSEG_MIN]
    fx,fy,cx,cy=K
    b1=np.stack([(L[:,0]-cx)/fx,(L[:,1]-cy)/fy,np.ones(len(L))],1); b2=np.stack([(L[:,2]-cx)/fx,(L[:,3]-cy)/fy,np.ones(len(L))],1)
    b1/=np.linalg.norm(b1,axis=1,keepdims=True); b2/=np.linalg.norm(b2,axis=1,keepdims=True)
    n=np.cross(b1,b2); nn=np.linalg.norm(n,axis=1); ok=nn>1e-4; n=n[ok]/nn[ok,None]
    return n,ln[ok]
def yaw_scores(N,Wt,u,grid):
    e1=np.cross(u,[1,0,0]); 
    if np.linalg.norm(e1)<.2: e1=np.cross(u,[0,1,0])
    e1/=np.linalg.norm(e1); e2=np.cross(u,e1)
    S=[]
    for psi in grid:
        a1=np.cos(psi)*e1+np.sin(psi)*e2; a2=-np.sin(psi)*e1+np.cos(psi)*e2
        r=np.stack([N@a1,N@a2,N@u],1)   # plane-normal . axis = sin(angle between line and axis)... residual
        S.append((Wt[:,None]*np.exp(-(r/0.03)**2)).max(1).sum()) if False else S.append((Wt*np.exp(-(r/0.03)**2).sum(1)).sum())
    return np.array(S),e1,e2
def manh_axes(psi,e1,e2,u): return np.stack([np.cos(psi)*e1+np.sin(psi)*e2,-np.sin(psi)*e1+np.cos(psi)*e2,u])
def one(zp):
    e=read_episode(zp,frames='lazy'); name=e.name
    ep=est_path(name)
    if ep is None: return name,None
    E=np.loadtxt(ep)[:,1:8]; N=len(E)
    c=e.config['camera']; K=(c['fx'],c['fy'],c['cx'],c['cy'])
    ft=e.frame_times; gt=e.ground_truth; tg=gt[:,0]; Rbc=np.asarray(e.T_body_camera)[:3,:3]
    Tb=poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(ft,tg[0],tg[-1])))[:,:3,:3]
    Rc=Tb@Rbc; Rg=[Rc[0].T@Rc[k] for k in range(len(ft))]   # cam k in cam0
    imu=e.imu; a0=imu[:20,1:4].mean(0); u=a0@Rbc; u/=np.linalg.norm(u)   # up in cam0
    Re=[q2R(E[k,3:7]) for k in range(N)]
    n=min(N,len(Rg),len(e.frames))
    grid=np.radians(np.arange(0,90,0.25))
    # frame-0 Manhattan: accumulate scores over first N0 frames (every 2nd) in cam0 frame
    Ns=[];Ws=[]; 
    for k in range(0,N0,2):
        g=e.frames[k]; g=g if g.ndim==2 else cv2.cvtColor(g,cv2.COLOR_RGB2GRAY)
        nk,ln=segs(g,K)
        if len(nk): Ns.append(nk@Re[k].T); Ws.append(ln)   # normals in cam0 frame: R n
    if not Ns: return name,dict(name=name,det=None)
    NN=np.concatenate(Ns); WW=np.concatenate(Ws); WW=WW/WW.sum()
    S,e1,e2=yaw_scores(NN,WW,u,grid); pb=int(np.argmax(S)); psi=grid[pb]
    A=manh_axes(psi,e1,e2,u)
    # confidence: fraction of weighted segments within 3 deg of an axis, and peak prominence
    r=np.abs(NN@A.T); frac=float((WW*(r.min(1)<0.052)).sum()); prom=float(S[pb]/(np.median(S)+1e-9))
    # per-frame refinement
    rows=[]
    for k in range(EV,n,EV):
        g=e.frames[k]; g=g if g.ndim==2 else cv2.cvtColor(g,cv2.COLOR_RGB2GRAY)
        nk,ln=segs(g,K); Rk=Re[k].copy(); Hh=np.eye(3)/PRIOR**2
        if len(nk)<4: rows.append((k,np.nan,np.nan,np.nan,0,np.nan,0,0,0,1)); continue
        for it in range(3):
            nw=nk@Rk.T                              # plane normals in world(cam0)
            res=nw@A.T                              # n_w . a  for 3 axes
            ax=np.argmin(np.abs(res),1); rr=res[np.arange(len(nw)),ax]
            ok=np.abs(rr)<0.05; 
            if ok.sum()<4: break
            w=np.minimum(ln[ok],200)/100.0*(1/(1+(rr[ok]/0.02)**2))
            J=np.cross(A[ax[ok]],nw[ok])             # r' = r - delta . (a x n_w)
            Hh=(J*w[:,None]).T@J/SIG_N**2+np.eye(3)/PRIOR**2; bb=(J*(w*rr[ok])[:,None]).T.sum(1)/SIG_N**2*(-1)*(-1)
            d=-np.linalg.solve(Hh,(J*(w*rr[ok])[:,None]).sum(0)/SIG_N**2*(-1))
            # solve min sum w (r - J d)^2/s^2 + |d|^2/P^2 -> (J'WJ/s^2 + I/P^2) d = J'W r/s^2
            d=np.linalg.solve(Hh,(J*(w*rr[ok])[:,None]).sum(0)/SIG_N**2)
            Rk=Exp(d)@Rk
        cov=np.linalg.inv(Hh); sy=float(np.sqrt(u@cov@u))
        eg=Log(Rk@Rg[k].T); ep_=Log(Re[k]@Rg[k].T)
        rows.append((k,float(np.linalg.norm(eg)),float(u@eg),float(u@ep_),int(ok.sum()),sy,*R2q(Rk)))
    return name,dict(name=name,psi=float(psi),frac=frac,prom=prom,rows=np.array(rows),T=ft[:n],nN=len(NN))
if __name__=='__main__':
    if sys.argv[1]=='--one':
        n,d=one(sys.argv[2]); np.save(P0+f'trackb/out/{n}.npy',np.array([d],dtype=object),allow_pickle=True)
    elif sys.argv[1]=='--list':
        print('\n'.join(flights()))
