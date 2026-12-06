"""vi.py : tightly coupled DPVO-VI (v1 prototype, torch/numpy).  IMU preintegration factors + gravity/bias/velocity states inside DPVO's keyframe GN BA.
World = camera-0 frame, metric after bootstrap.  poses_ are w2c lietorch; c2w R,p used in IMU factors."""
import numpy as np, torch, json, glob
from torch.func import jacrev
from dpvo import projective_ops as pops
from dpvo.lietorch import SE3
from dpvo.ba import safe_scatter_add_mat, safe_scatter_add_vec, block_matmul, disp_retr, pose_retr
C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
G0=9.81
def hat(v): return np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
def Exp(w):
    th=np.linalg.norm(w)
    if th<1e-9: return np.eye(3)+hat(w)
    K=hat(w/th); return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def Log(R):
    c=np.clip((np.trace(R)-1)/2,-1,1); th=np.arccos(c); v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/2
    return v if th<1e-7 else v*th/np.sin(th)
def rjac(w):
    th=np.linalg.norm(w)
    if th<1e-7: return np.eye(3)-0.5*hat(w)
    K=hat(w); return np.eye(3)-(1-np.cos(th))/th**2*K+(th-np.sin(th))/th**3*K@K
# torch versions
def thatT(v):
    z=torch.zeros((),dtype=v.dtype); return torch.stack([torch.stack([z,-v[2],v[1]]),torch.stack([v[2],z,-v[0]]),torch.stack([-v[1],v[0],z])])
def ExpT(w):
    th=torch.sqrt((w*w).sum()+1e-18); K=thatT(w); I=torch.eye(3,dtype=w.dtype)
    return I+torch.sin(th)/th*K+(1-torch.cos(th))/th**2*K@K
def LogT(R):
    v=torch.stack([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/2; s=torch.sqrt((v*v).sum()+1e-18)
    c=((R[0,0]+R[1,1]+R[2,2]-1)/2).clamp(-1+1e-12,1-1e-12); th=torch.atan2(s,c)
    return v*(th/s)
def q2R(q):
    x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

class IMU:
    def __init__(s,f):
        m=json.load(open(C+f'data/{f}/meta.json')); Rbc=np.array(m['T_body_cam'])[:3,:3]
        I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=','); s.t=I[:,0]*1e-9; s.w=I[:,1:4]@Rbc; s.a=I[:,4:7]@Rbc
        s.T=np.loadtxt(C+f'data/{f}/times.txt'); s.cache={}
    def preint(s,i,j,bg,ba):
        key=(i,j); c=s.cache.get(key)
        if c is not None and np.abs(c['bg0']-bg).max()<2e-3 and np.abs(c['ba0']-ba).max()<2e-2: return c
        k0=np.searchsorted(s.t,s.T[i]+1e-7,'right'); k1=np.searchsorted(s.t,s.T[j]+1e-7,'right')
        dR=np.eye(3); dv=np.zeros(3); dp=np.zeros(3); JR=np.zeros((3,3)); Jvg=np.zeros((3,3)); Jva=np.zeros((3,3)); Jpg=np.zeros((3,3)); Jpa=np.zeros((3,3)); dt_tot=0.
        for k in range(k0,k1):
            dt=s.t[k]-s.t[k-1]; ac=s.a[k]-ba; wc=s.w[k]-bg
            dp=dp+dv*dt+0.5*dR@ac*dt*dt; dv=dv+dR@ac*dt
            Jpa=Jpa+Jva*dt-0.5*dR*dt*dt; Jpg=Jpg+Jvg*dt-0.5*dR@hat(ac)@JR*dt*dt
            Jva=Jva-dR*dt; Jvg=Jvg-dR@hat(ac)@JR*dt
            dRk=Exp(wc*dt); JR=dRk.T@JR-rjac(wc*dt)*dt; dR=dR@dRk; dt_tot+=dt
        c=dict(dR=dR,dv=dv,dp=dp,dt=dt_tot,JR=JR,Jvg=Jvg,Jva=Jva,Jpg=Jpg,Jpa=Jpa,bg0=bg.copy(),ba0=ba.copy()); s.cache[key]=c; return c

def ba_parts(poses,patches,intrinsics,targets,weights,lmbda,ii,jj,kk,bounds,fixedp):
    """DPVO BA internals: returns pose Schur system (S [6n,6n], y [6n]), and landmark back-substitution data."""
    b=1; n=max(ii.max().item(),jj.max().item())+1
    coords,v,(Ji,Jj,Jz)=pops.transform(poses,patches,intrinsics,ii,jj,kk,jacobian=True)
    p=coords.shape[3]; r=targets-coords[...,p//2,p//2,:]; v=v*(r.norm(dim=-1)<250).float()
    inb=(coords[...,p//2,p//2,0]>bounds[0])&(coords[...,p//2,p//2,1]>bounds[1])&(coords[...,p//2,p//2,0]<bounds[2])&(coords[...,p//2,p//2,1]<bounds[3]); v=v*inb.float()
    r=(v[...,None]*r).unsqueeze(-1); weights=(v[...,None]*weights).unsqueeze(-1)
    wJiT=(weights*Ji).transpose(2,3); wJjT=(weights*Jj).transpose(2,3); wJzT=(weights*Jz).transpose(2,3)
    Bii=wJiT@Ji; Bij=wJiT@Jj; Bji=wJjT@Ji; Bjj=wJjT@Jj; Eik=wJiT@Jz; Ejk=wJjT@Jz; vi=wJiT@r; vj=wJjT@r
    ii=ii-fixedp; jj=jj-fixedp; nn=n-fixedp; kx,kk2=torch.unique(kk,return_inverse=True,sorted=True); m=len(kx)
    B=(safe_scatter_add_mat(Bii,ii,ii,nn,nn)+safe_scatter_add_mat(Bij,ii,jj,nn,nn)+safe_scatter_add_mat(Bji,jj,ii,nn,nn)+safe_scatter_add_mat(Bjj,jj,jj,nn,nn)).view(b,nn,nn,6,6)
    E=(safe_scatter_add_mat(Eik,ii,kk2,nn,m)+safe_scatter_add_mat(Ejk,jj,kk2,nn,m)).view(b,nn,m,6,1)
    Cc=safe_scatter_add_vec(wJzT@Jz,kk2,m); vv=(safe_scatter_add_vec(vi,ii,nn)+safe_scatter_add_vec(vj,jj,nn)).view(b,nn,1,6,1); w=safe_scatter_add_vec(wJzT@r,kk2,m)
    Q=1.0/(Cc+lmbda); EQ=E*Q[:,None]
    S=B-block_matmul(EQ,E.permute(0,2,1,4,3)); y=vv-block_matmul(EQ,w.unsqueeze(2))
    S=S.permute(0,1,3,2,4).reshape(nn*6,nn*6); y=y.reshape(nn*6)
    res=float((v[...,None]*(targets-coords[...,p//2,p//2,:])).norm(dim=-1).sum()/v.sum().clamp(min=1))
    return S,y,dict(E=E,Q=Q,w=w,kx=kx,nn=nn,res=res)

class VIState:
    """persistent VI state: velocities keyed by frame index, biases, gravity, noise params"""
    def __init__(s,imu,prm=None):
        s.imu=imu; s.vel={}; s.bg=np.zeros(3); s.ba=np.zeros(3); s.g=np.array([0,0,-G0]); s.on=False; s.bgref=np.zeros(3); s.rho=0.0; s.rho_hat=0.0; s.Lam=1/0.2**2
        s.prm=dict(sg=0.05,sa=0.23,sbg=2e-3,sba=2e-2,sv=0.5,sgrav=0.05,floor_R=3e-3,floor_v=0.02,floor_p=0.01,abs_a=0.1,abs_g=0.02); s.prm.update(prm or {})
        s.stats=dict(chi2=np.nan,res=np.nan,jump=0.)
    def pair_sig(s,dt):
        p=s.prm; return np.array([max(p['sg']*np.sqrt(dt),p['floor_R'])]*3+[max(p['sa']*np.sqrt(dt),p['floor_v'])]*3+[max(p['sa']*np.sqrt(dt**3/3),p['floor_p'])]*3)

def imu_system(st, ts, Rc, pc, nfree, t0i, solveg=True):
    """ts: frame idx list for KF t0-1..n-1 (nfree+1 entries, first fixed-pose). Rc,pc: numpy c2w (nfree+1). returns H,b (dense, order: xi(6nfree) dv(3(nfree+1)) dbg dba theta), chi2info"""
    K=len(ts); nx=6*nfree+3*K+10
    pre=[st.imu.preint(ts[a],ts[a+1],st.bg,st.ba) for a in range(K-1)]
    V0=torch.tensor(np.array([st.vel[t] for t in ts]),dtype=torch.float64); bg0=torch.tensor(st.bg); ba0=torch.tensor(st.ba); g0=torch.tensor(st.g)
    Rt=torch.tensor(np.array(Rc),dtype=torch.float64); pt=torch.tensor(np.array(pc),dtype=torch.float64)
    P=[{k:(torch.tensor(v) if isinstance(v,np.ndarray) else v) for k,v in c.items()} for c in pre]
    sig=[torch.tensor(st.pair_sig(c['dt'])) for c in pre]
    vprev=V0.clone(); bgp=bg0.clone(); bap=ba0.clone()
    def f(x):
        xi=x[:6*nfree].view(nfree,6); dv=x[6*nfree:6*nfree+3*K].view(K,3); dbg=x[6*nfree+3*K:6*nfree+3*K+3]; dba=x[6*nfree+3*K+3:6*nfree+3*K+6]; th=x[6*nfree+3*K+6:6*nfree+3*K+9]; drho=x[-1]; lam=torch.exp(torch.tensor(st.rho,dtype=torch.float64)+drho)
        R=[Rt[0]]; p=[lam*pt[0]]
        for m in range(nfree):
            R.append(Rt[m+1]@ExpT(-xi[m,3:])); p.append(lam*(pt[m+1]-Rt[m+1]@xi[m,:3]))
        v=V0+dv; bg=bg0+dbg; ba=ba0+dba; g=ExpT(th)@g0; out=[]
        for a in range(K-1):
            c=P[a]; dt=c['dt']; db_g=bg-c['bg0']; db_a=ba-c['ba0']
            dR=c['dR']@ExpT(c['JR']@db_g); dvv=c['dv']+c['Jvg']@db_g+c['Jva']@db_a; dpp=c['dp']+c['Jpg']@db_g+c['Jpa']@db_a
            rR=LogT(dR.T@R[a].T@R[a+1]); rv=R[a].T@(v[a+1]-v[a]-g*dt)-dvv; rp=R[a].T@(p[a+1]-p[a]-v[a]*dt-0.5*g*dt*dt)-dpp
            out.append(torch.cat([rR,rv,rp])/sig[a])
        pm=st.prm
        out.append((bg-bgp)/pm['sbg']); out.append((ba-bap)/pm['sba']); out.append((bg-torch.tensor(st.bgref))/pm['abs_g']); out.append(ba/pm['abs_a']); out.append(dv[0]/pm['sv']*0+(v[0]-vprev[0])/pm['sv']); out.append(th/pm['sgrav'] if solveg else th*1e3); out.append(torch.sqrt(torch.tensor(st.Lam,dtype=torch.float64))*(torch.log(lam)-st.rho_hat).reshape(1))
        return torch.cat(out)
    x0=torch.zeros(nx,dtype=torch.float64); r0=f(x0); J=jacrev(f)(x0)
    H=(J.T@J).numpy(); b=-(J.T@r0).numpy()
    nres=9*(K-1); chi2=float((r0[:nres]**2).mean())
    return H,b,chi2,float(st.Lam)

