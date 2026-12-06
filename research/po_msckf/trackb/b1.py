"""b1.py: offline compass from the dumped C line segments (po_d80 stderr 'L' lines). MAP-GN against a frame-anchored Manhattan basis. -> trackb/b1_res.npy"""
import sys,glob,re,os,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
from ekf import q2R,Log,Exp
R_='/data/backups/rganapa/Sebastian/eecs116_projects/research/'; P0=R_+'po_msckf/'; GE='/data/backups/rganapa/Sebastian/gen3/evals/'
TAG=os.environ.get('TAG','po_d80')
SN=float(os.environ.get('SN','0.012')); PRIOR=0.026; N0=int(os.environ.get('N0','40')); EV=4
def load(p):
    S={}
    for l in open(p):
        if l.startswith('L '):
            t=l.split(); k=int(t[1]); n=int(t[2]); a=np.array(t[3:3+5*n],float).reshape(n,5); S[k]=a
    return S
def normals(a):
    b1=np.stack([a[:,0],a[:,1],np.ones(len(a))],1); b2=np.stack([a[:,2],a[:,3],np.ones(len(a))],1)
    b1/=np.linalg.norm(b1,axis=1,keepdims=True); b2/=np.linalg.norm(b2,axis=1,keepdims=True)
    n=np.cross(b1,b2); nn=np.linalg.norm(n,axis=1); ok=nn>1e-5
    return n[ok]/nn[ok,None],a[ok,4]
def anchor(NN,WW,u):
    # horizontal-axis yaw from plane normals: n.(cos psi e1 + sin psi e2)=0 ; vote psi0=atan2(-n.e1, n.e2) mod 90 (4x fold)
    e1=np.cross(u,[1,0,0]); 
    if np.linalg.norm(e1)<.2: e1=np.cross(u,[0,1,0])
    e1/=np.linalg.norm(e1); e2=np.cross(u,e1)
    nz=NN@u; n1=NN@e1; n2=NN@e2; nxy=np.hypot(n1,n2)
    ok=(np.abs(nz)>0.2)&(nxy>0.2)&(np.abs(nz)<0.98)
    ph=np.arctan2(-n1[ok],n2[ok]); w=WW[ok]*nxy[ok]
    C=(w*np.exp(4j*ph)).sum(); psi=np.angle(C)/4
    ax=[np.cos(psi)*e1+np.sin(psi)*e2,-np.sin(psi)*e1+np.cos(psi)*e2,u]
    r=np.abs(NN@np.array(ax).T); frac=float((WW*(r.min(1)<0.05)).sum()/WW.sum())
    # peak prominence on 4x histogram
    h=np.histogram((ph%(np.pi/2)),bins=90,range=(0,np.pi/2),weights=w)[0]; h=np.convolve(np.r_[h[-2:],h,h[:2]],np.ones(5),'same')[2:-2]
    prom=float(h.max()/(h.mean()+1e-12)); coh=float(abs(C)/(w.sum()+1e-12))
    return np.array(ax),frac,prom,coh
def one(zp):
    e=read_episode(zp,frames='none'); name=e.name
    p=glob.glob(GE+f'{TAG}/pool91/*/{name}/report/logs/*/stderr.txt')
    if not p: return name,None
    S=load(p[0]); E=np.loadtxt(p[0].replace('stderr.txt','estimate.tum'))[:,1:8]; N=len(E)
    ft=e.frame_times; gt=e.ground_truth; tg=gt[:,0]; Rbc=np.asarray(e.T_body_camera)[:3,:3]
    Tb=poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(ft,tg[0],tg[-1])))[:,:3,:3]; Rc=Tb@Rbc
    Rg=lambda k: Rc[0].T@Rc[k]
    a0=e.imu[:20,1:4].mean(0)@Rbc; u=a0/np.linalg.norm(a0)
    Re=[q2R(E[k,3:7]) for k in range(N)]
    NN=[];WW=[]
    for k in range(2,N0,2):
        if k in S and len(S[k]):
            n,w=normals(S[k]); NN.append(n@Re[k].T); WW.append(w)
    if not NN: return name,dict(name=name,rows=np.zeros((0,6)),frac=0,prom=0,coh=0,nseg=0)
    NN=np.concatenate(NN); WW=np.concatenate(WW)
    A,frac,prom,coh=anchor(NN,WW,u)
    rows=[]
    for k in range(N0+2,N,EV):
        kk=k if k in S else (k+1 if k+1 in S else None)
        if kk is None or not len(S[kk]): continue
        n,w=normals(S[kk]); Rk=Re[kk].copy(); Hh=np.eye(3)/PRIOR**2
        for it in range(2):
            nw=n@Rk.T; res=nw@A.T; ax=np.argmin(np.abs(res),1); rr=res[np.arange(len(nw)),ax]; ok=np.abs(rr)<0.05
            if ok.sum()<4: break
            ww=np.minimum(w[ok],60)/30.0/(1+(rr[ok]/0.02)**2); J=np.cross(A[ax[ok]],nw[ok])
            Hh=(J*ww[:,None]).T@J/SN**2+np.eye(3)/PRIOR**2
            d=np.linalg.solve(Hh,(J*(ww*rr[ok])[:,None]).sum(0)/SN**2)   # same sign convention as b0 (r' = r - J d)
            Rk=Exp(d)@Rk
        cov=np.linalg.inv(Hh); sy=float(np.sqrt(u@cov@u))
        eg=Log(Rk@Rg(kk).T); ep=Log(Re[kk]@Rg(kk).T)
        rows.append((kk,float(u@eg),float(u@ep),int(ok.sum()),sy,float(np.linalg.norm(eg))))
    return name,dict(name=name,rows=np.array(rows),frac=frac,prom=prom,coh=coh,nseg=len(NN),T=ft)
if __name__=='__main__':
    fl=sorted(glob.glob(P0+'pool91/*.zip')); out={}
    for z in fl:
        n,d=one(os.path.realpath(z))
        if d is not None: out[n]=d
    np.save(P0+f'trackb/b1_res_{TAG}.npy',np.array([out],dtype=object),allow_pickle=True); print(len(out))
