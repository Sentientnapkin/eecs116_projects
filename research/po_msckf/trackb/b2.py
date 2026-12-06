"""b2.py: offline compass from the dedicated half-res segment detector dumps (po_d80s). Variants: min length L, init-only (2 horizontal VPs per update) vs locked-single-VP (1 horizontal VP + vertical)."""
import sys,glob,os,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
from ekf import q2R,Log,Exp
R_='/data/backups/rganapa/Sebastian/eecs116_projects/research/'; P0=R_+'po_msckf/'; GE='/data/backups/rganapa/Sebastian/gen3/evals/'
TAG='po_d80s'; SN=0.008; PRIOR=0.026; N0=int(os.environ.get('N0','60')); SFMAX=float(os.environ.get('SFMAX','0.75')); NH=int(os.environ.get('NH','3')); NV=int(os.environ.get('NV','2')); TMAX=400
def load(p):
    S={};SF={}
    for l in open(p):
        if l.startswith('L '):
            t=l.split(); k=int(t[1]); n=int(t[2]); S[k]=np.array(t[3:3+5*n],float).reshape(n,5)
        elif l.startswith('SF '):
            t=l.split(); SF[int(t[1])]=float(t[2])
    return S,SF
def normals(a,L):
    a=a[a[:,4]>=L]
    if not len(a): return np.zeros((0,3)),np.zeros(0)
    b1=np.stack([a[:,0],a[:,1],np.ones(len(a))],1); b2=np.stack([a[:,2],a[:,3],np.ones(len(a))],1)
    b1/=np.linalg.norm(b1,axis=1,keepdims=True); b2/=np.linalg.norm(b2,axis=1,keepdims=True)
    n=np.cross(b1,b2); nn=np.linalg.norm(n,axis=1); ok=nn>1e-5
    return n[ok]/nn[ok,None],a[ok,4]
def basis(u):
    e1=np.cross(u,[1,0,0]); 
    if np.linalg.norm(e1)<.2: e1=np.cross(u,[0,1,0])
    e1/=np.linalg.norm(e1); return e1,np.cross(u,e1)
def vps(NN,WW,u,e1,e2):
    """returns psi, support counts (n_h1,n_h2,n_v), vertical-VP consistency angle"""
    nz=NN@u; n1=NN@e1; n2=NN@e2; nxy=np.hypot(n1,n2)
    ok=(np.abs(nz)>0.2)&(nxy>0.2)&(np.abs(nz)<0.98)
    if ok.sum()<3: return None
    ph=np.arctan2(-n1[ok],n2[ok]); w=WW[ok]*nxy[ok]
    psi=np.angle((w*np.exp(4j*ph)).sum())/4
    a1=np.cos(psi)*e1+np.sin(psi)*e2; a2=-np.sin(psi)*e1+np.cos(psi)*e2
    r1=np.abs(NN@a1); r2=np.abs(NN@a2)
    nh1=int((r1<0.05).sum()); nh2=int((r2<0.05).sum())
    vert=np.abs(nz)<0.05; nv=int(vert.sum())
    vang=np.nan
    if nv>=2:
        M=(NN[vert].T*WW[vert])@NN[vert]; ev,evec=np.linalg.eigh(M); d=evec[:,0]; vang=float(np.arccos(min(1,abs(d@u))))   # direction most orthogonal to all vertical-line normals
    return psi,(a1,a2),nh1,nh2,nv,vang
def one(zp,L,single):
    e=read_episode(zp,frames='none'); name=e.name
    p=glob.glob(GE+f'{TAG}/pool91/*/{name}/report/logs/*/stderr.txt')
    if not p: return name,None
    S,SF=load(p[0]); E=np.loadtxt(p[0].replace('stderr.txt','estimate.tum'))[:,1:8]; N=len(E)
    ft=e.frame_times; gt=e.ground_truth; tg=gt[:,0]; Rbc=np.asarray(e.T_body_camera)[:3,:3]
    Tb=poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(ft,tg[0],tg[-1])))[:,:3,:3]; Rc=Tb@Rbc
    Rg=lambda k: Rc[0].T@Rc[k]
    u=(e.imu[:20,1:4].mean(0)@Rbc); u/=np.linalg.norm(u); e1,e2=basis(u)
    Re=[q2R(E[k,3:7]) for k in range(N)]
    ks=sorted(k for k in S if k<N)
    nl=np.mean([ (S[k][:,4]>=L).sum() for k in ks]) if ks else 0
    NN=[];WW=[];A=None;lock=None; rows=[]; epochs=0
    for k in ks:
        n,w=normals(S[k],L)
        sf=SF.get(k,0.5)
        if A is None:
            if k>TMAX: break
            if len(n): NN.append(n@Re[k].T); WW.append(w)
            # keep a sliding window of the last ~N0 frames
            while NN and sum(1 for _ in NN)>N0//8+1: NN.pop(0); WW.pop(0)
            if k>=24 and NN:
                NNc=np.concatenate(NN); WWc=np.concatenate(WW); v=vps(NNc,WWc,u,e1,e2)
                if v and sf<SFMAX and v[2]>=NH and v[3]>=NH and v[4]>=NV and v[5]<0.05:   # 2 perpendicular horizontal VPs + vertical VP consistent with gravity
                    A=np.array([v[1][0],v[1][1],u]); lock=k
            continue
        # updates
        if k<lock+8 or len(n)<4 or sf>=SFMAX: continue
        epochs+=1
        nw=n@Re[k].T; res=nw@A.T; ax=np.argmin(np.abs(res),1); rr=res[np.arange(len(nw)),ax]; ok=np.abs(rr)<0.05
        c1=int((ok&(ax==0)).sum()); c2=int((ok&(ax==1)).sum()); cv=int((ok&(ax==2)).sum())
        if single: good=(max(c1,c2)>=NH and cv>=1)
        else: good=(c1>=NH and c2>=NH and cv>=1)
        if not good: continue
        Rk=Re[k].copy(); Hh=np.eye(3)/PRIOR**2
        for it in range(2):
            nw=n@Rk.T; res=nw@A.T; ax=np.argmin(np.abs(res),1); rr=res[np.arange(len(nw)),ax]; ok=np.abs(rr)<0.05
            if ok.sum()<4: break
            ww=np.minimum(w[ok],60)/30.0/(1+(rr[ok]/0.02)**2); J=np.cross(A[ax[ok]],nw[ok])
            Hh=(J*ww[:,None]).T@J/SN**2+np.eye(3)/PRIOR**2
            d=np.linalg.solve(Hh,(J*(ww*rr[ok])[:,None]).sum(0)/SN**2); Rk=Exp(d)@Rk
        sy=float(np.sqrt(u@np.linalg.inv(Hh)@u)); eg=Log(Rk@Rg(k).T)
        rows.append((k,float(u@eg),float(u@Log(Re[k]@Rg(k).T)),sy,float(np.linalg.norm(eg))))
    return name,dict(name=name,locked=A is not None,lock=lock,rows=np.array(rows),nl=nl,epochs=epochs)
if __name__=='__main__':
    fl=sorted(glob.glob(P0+'pool91/*.zip'))
    for L in (16,20,24,32):
        for single in (0,1):
            out={}
            for z in fl:
                n,d=one(os.path.realpath(z),L,single)
                if d is not None: out[n]=d
            print(f'== L={L} variant={"locked-single-VP" if single else "init-only(2 VPs per update)"}')
            for g,k in (('room','-ro-'),('wh','-wa-'),('forest','-fo-')):
                v=[d for n,d in out.items() if k in n]
                lk=[d for d in v if d['locked']]
                e=[];pe=[];ur=[]
                for d in lk:
                    a=d['rows']; 
                    if len(a)==0: continue
                    ok=a[:,0]*0.05>=30
                    if ok.sum()>=3: e.append(np.median(np.abs(a[ok,1]))); pe.append(np.median(np.abs(a[ok,2])))
                    ur.append(len(a)/max(1,d['epochs']))
                print(f' {g}: n={len(v)} locked {len(lk)}/{len(v)}; lines/frame(L) med {np.median([d["nl"] for d in v]):.1f}; err>=30s median {np.median(e)*1e3 if e else float("nan"):.1f} mrad over {len(e)} flights (prior {np.median(pe)*1e3 if pe else float("nan"):.1f}); update rate {np.mean(ur) if ur else float("nan"):.2f}')
