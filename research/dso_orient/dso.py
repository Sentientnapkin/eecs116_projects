"""dso.py : classical sparse direct photometric BA (DSO-style) producing causal camera orientation relative to frame 0.
No neural nets. numpy only (+cv2 for image IO / pyrDown). Usage: python dso.py FLIGHT_ID [tag]  -> out/TAG/FLIGHT.npy ([N,4] xyzw c2w quats, [N] health)
State per keyframe: pose (R,p cam->world, world=cam0), affine (a,b), gyro bias bg.  Points: inverse depth in host KF.
"""
import numpy as np, cv2, sys, os, json, time
R_='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
CD=R_+'c0_ceiling/data/'
PAT=np.array([[0,-2],[-1,-1],[1,-1],[-2,0],[0,0],[2,0],[-1,1],[0,2]],float)
NP=len(PAT)
# ---------------------------------------------------------------- params
P=dict(KF_GAP=10, NKF=8, NPTS=56, LVL=3, VIS_SIG=8.0, VIS_DISC=1.0, HUBER=9.0, GC=40.0, GYRO_SIG_S=3.5e-4, GYRO_INFL=1.0, BW=6e-4,
       RHO0=0.15, RHO_PRIOR_REL=0.5, SCAN_K=24, SCAN_RANGE=8.0, BA_ITERS=6, TR_ITERS=6, TR_ROT_PRIOR=5e-3, TR_P_PRIOR=0.1, SCAN_REFS=3, ORACLE=0, SRT0=0.02, SRT1=0.05, FREL=0, FIXP=0, GTPOS=0, RHOMAX=99.0, FILT=0, RHO_INF=0.0, TRIM=0.0, KILL0=0, TRK_NKF=8,
       A_SIG=0.15, B_SIG=8.0, BG_SIG0=0.015, MAXNPTS_TRACK=400, GRADTH=6.0, HALF=1)
def hat(v): return np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
def Exp(w):
    a=np.sqrt(w@w)
    if a<1e-9: return np.eye(3)+hat(w)
    K=hat(w/a); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def Log(Rm):
    c=(np.trace(Rm)-1)/2; c=min(1,max(-1,c)); a=np.arccos(c)
    v=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])
    if a<1e-7: return 0.5*v
    return v*a/(2*np.sin(a))
def R2q(Rm):
    t=np.trace(Rm)
    if t>0: s=np.sqrt(t+1)*2; q=np.array([(Rm[2,1]-Rm[1,2])/s,(Rm[0,2]-Rm[2,0])/s,(Rm[1,0]-Rm[0,1])/s,s/4])
    else:
        i=np.argmax(np.diag(Rm)); j,k=(i+1)%3,(i+2)%3; s=np.sqrt(Rm[i,i]-Rm[j,j]-Rm[k,k]+1)*2
        q=np.zeros(4); q[i]=s/4; q[3]=(Rm[k,j]-Rm[j,k])/s; q[j]=(Rm[j,i]+Rm[i,j])/s; q[k]=(Rm[k,i]+Rm[i,k])/s
    return q/np.linalg.norm(q)
def q2R(q):
    x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def hatb(v):  # [n,3]->[n,3,3]
    o=np.zeros(v.shape[:-1]+(3,3)); o[...,0,1]=-v[...,2]; o[...,0,2]=v[...,1]; o[...,1,0]=v[...,2]; o[...,1,2]=-v[...,0]; o[...,2,0]=-v[...,1]; o[...,2,1]=v[...,0]; return o
# ---------------------------------------------------------------- data
class Flight:
    def __init__(s,f,half=1):
        s.f=f; m=json.load(open(CD+f'{f}/meta.json')); s.Rbc=np.array(m['T_body_cam'])[:3,:3]
        I=np.loadtxt(CD+f'{f}/imu.csv',delimiter=','); s.t=I[:,0]*1e-9; s.w=I[:,1:4]@s.Rbc; s.acc=I[:,4:7]@s.Rbc
        s.T=np.loadtxt(CD+f'{f}/times.txt'); s.N=len(s.T)
        sc=0.5 if half else 1.0; s.sc=sc
        s.K=np.array([m['fx']*sc,m['fy']*sc,(m['cx']+.5)*sc-.5,(m['cy']+.5)*sc-.5])
        s.gt=np.loadtxt(CD+f'{f}/gt_rel.tum')[:,1:8]
        # per-frame gyro increments (bg=0) and bias Jacobians, interval k->k+1 : imu samples 10+10k .. 10+10k+9
        s.dRf=[];s.Jf=[]
        for k in range(s.N-1):
            k0=10*k+10; dR=np.eye(3); J=np.zeros((3,3))
            for i in range(k0,k0+10):
                dt=(s.t[i+1]-s.t[i]) if i+1<len(s.t) else 0.005; E=Exp(s.w[i]*dt); dR=dR@E; J=E.T@J-np.eye(3)*dt
            s.dRf.append(dR); s.Jf.append(J)
        s.imgs={}
    def img(s,k):
        g=cv2.imread(CD+f'{s.f}/images/{k:04d}.png',cv2.IMREAD_GRAYSCALE)
        if s.sc!=1.0: g=cv2.resize(g,None,fx=s.sc,fy=s.sc,interpolation=cv2.INTER_AREA)
        return g.astype(np.float32)
    def preint(s,i,j,bg):
        """rotation increment cam i -> cam j with bias bg, plus d/dbg (right pert.)"""
        dR=np.eye(3); J=np.zeros((3,3))
        for k in range(i,j):
            E=s.dRf[k]@Exp(s.Jf[k]@bg); dR=dR@E; J=E.T@J+s.Jf[k]
        return dR,J
def pyramid(g,L):
    out=[]
    for l in range(L):
        gx=np.zeros_like(g); gy=np.zeros_like(g)
        gx[:,1:-1]=(g[:,2:]-g[:,:-2])*0.5; gy[1:-1]=(g[2:]-g[:-2])*0.5
        out.append(np.stack([g,gx,gy],-1))
        if l<L-1: g=cv2.pyrDown(g)
    return out
def samp(T,u,v):
    H,W=T.shape[:2]
    ok=(u>=1.5)&(u<W-2.5)&(v>=1.5)&(v<H-2.5)
    uc=np.clip(u,1.5,W-2.5); vc=np.clip(v,1.5,H-2.5); x0=uc.astype(np.int32); y0=vc.astype(np.int32)
    fx=(uc-x0)[...,None]; fy=(vc-y0)[...,None]
    c=T[y0,x0]*(1-fx)*(1-fy)+T[y0,x0+1]*fx*(1-fy)+T[y0+1,x0]*(1-fx)*fy+T[y0+1,x0+1]*fx*fy
    return c,ok
class Frame:
    def __init__(s,idx,pyr,R,p,a=0.,b=0.): s.idx=idx; s.pyr=pyr; s.R=R.copy(); s.p=p.copy(); s.a=a; s.b=b
def hubE(r): H=P['HUBER']; a=np.abs(r); return np.where(a<H,r*r,2*H*a-H*H)
def lvlK(K,l):
    s=0.5**l; return np.array([K[0]*s,K[1]*s,(K[2]+.5)*s-.5,(K[3]+.5)*s-.5])
# ---------------------------------------------------------------- residual
def host_patch(fr,u,v,K,l):
    """raw host intensity + gradient weights at points (u,v) given in LEVEL-0 pixel coords; pattern in level-l pixels."""
    s=0.5**l; uu=((u+.5)*s-.5)[:,None]+PAT[None,:,0]; vv=((v+.5)*s-.5)[:,None]+PAT[None,:,1]
    c,ok=samp(fr.pyr[l],uu,vv); g2=c[...,1]**2+c[...,2]**2
    return uu,vv,c[...,0],P['GC']**2/(P['GC']**2+g2),ok
def residuals(Kl,uu,vv,Ih,wg,okh,rho,Rh,ph,ah,bh,tgt,Rt,pt,at,bt,jac=True):
    """one (host-point, target) set, arrays [n,8]/[n]. Rh,ph.. per-pair arrays ([n,3,3],[n,3],[n]...) or broadcast. tgt: pyramid level image.
    returns r, w, (jacobian pieces)"""
    fx,fy,cx,cy=Kl
    ray=np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu)],-1)           # [n,8,3]
    Rth=np.einsum('nji,njk->nik',Rt,Rh)                                  # Rt^T Rh
    tth=np.einsum('nji,nj->ni',Rt,ph-pt)                                 # Rt^T (ph-pt)
    q=np.einsum('nik,npk->npi',Rth,ray)+rho[:,None,None]*tth[:,None,:]
    z=q[...,2]; zz=np.where(z>0.05,z,0.05)
    pu=fx*q[...,0]/zz+cx; pv=fy*q[...,1]/zz+cy
    c,ok=samp(tgt,pu,pv); ok=ok&(z>0.05)&okh
    ea=np.exp(-at)[:,None]; Jt=ea*(c[...,0]-bt[:,None]); Jh=np.exp(-ah)[:,None]*(Ih-bh[:,None])
    r=Jt-Jh
    if P['TRIM']>0:
        wk=wg*ok; mr=(wk*np.abs(r)).sum(1)/np.maximum(wk.sum(1),1e-9); ok=ok&(mr<P['TRIM'])[:,None]
    hub=np.where(np.abs(r)<P['HUBER'],1.0,P['HUBER']/np.maximum(np.abs(r),1e-9))
    w=wg*hub*ok
    if not jac: return r,w,ok
    gI=ea[...,None]*c[...,1:3]                                           # [n,8,2]
    # d pix / d q
    iz=1.0/zz
    Pm=np.zeros(q.shape[:-1]+(2,3)); Pm[...,0,0]=fx*iz; Pm[...,0,2]=-fx*q[...,0]*iz*iz; Pm[...,1,1]=fy*iz; Pm[...,1,2]=-fy*q[...,1]*iz*iz
    gP=np.einsum('npc,npck->npk',gI,Pm)                                   # dr/dq [n,8,3]
    Rtt=np.swapaxes(Rt,1,2)
    dth_h=-np.einsum('npk,nkj,npjl->npl',gP,Rth,hatb(ray))               # [n,8,3]
    dp_h=rho[:,None,None]*np.einsum('npk,nkj->npj',gP,Rtt)
    dth_t=np.einsum('npk,npkl->npl',gP,hatb(q))
    dp_t=-dp_h
    drho=np.einsum('npk,nk->np',gP,tth)
    da_t=-Jt; db_t=-ea*np.ones_like(Jt); da_h=Jh; db_h=np.exp(-ah)[:,None]*np.ones_like(Jt)
    Jhs=np.concatenate([dth_h,dp_h,da_h[...,None],db_h[...,None]],-1); Jts=np.concatenate([dth_t,dp_t,da_t[...,None],db_t[...,None]],-1)
    return r,w,ok,Jhs,Jts,drho
def track_frame(fl,fr_new,win_pts,Kfull,R0,p0,a0,b0,sp=0.01):
    """pose-only GN of new frame vs window points. win_pts: list of (frame, u,v,rho,alive) per KF. returns R,p,a,b,ok_frac,E"""
    R=R0.copy(); p=p0.copy(); a=a0; b=b0; Rp=R0.copy(); pp0=p0.copy(); sr=P['TR_ROT_PRIOR']
    for l in range(P['LVL']-1,-1,-1):
        Kl=lvlK(Kfull,l); tg=fr_new.pyr[l]
        pre=[]
        for (kf,u,v,rho,alive) in win_pts:
            if alive.sum()==0: continue
            uu,vv,Ih,wg,okh=host_patch(kf,u[alive],v[alive],Kfull,l)
            pre.append((kf,uu,vv,Ih,wg,okh,rho[alive]))
        if not pre: break
        lam=1e-3; Ecur=None
        for it in range(P['TR_ITERS']):
            H=np.zeros((8,8)); g=np.zeros(8); E=0; n=0
            for (kf,uu,vv,Ih,wg,okh,rho) in pre:
                m=len(rho)
                rr,w,ok,Jh,Jt,dr=residuals(Kl,uu,vv,Ih,wg,okh,rho,np.broadcast_to(kf.R,(m,3,3)),np.broadcast_to(kf.p,(m,3)),np.full(m,kf.a),np.full(m,kf.b),tg,np.broadcast_to(R,(m,3,3)),np.broadcast_to(p,(m,3)),np.full(m,a),np.full(m,b))
                J=Jt.reshape(-1,8); wf=w.reshape(-1); rf=rr.reshape(-1)
                H+=(J*wf[:,None]).T@J; g+=(J*wf[:,None]).T@rf; E+=0.5*np.sum((wg*ok).reshape(-1)*hubE(rf)); n+=int((wf>0).sum())
            # priors
            H[:3,:3]+=np.eye(3)/ (P['TR_ROT_PRIOR']**2)*0 ;
            H/=P['VIS_SIG']**2; g/=P['VIS_SIG']**2; E/=P['VIS_SIG']**2
            H[3:6,3:6]+=np.eye(3)/P['TR_P_PRIOR']**2*0.0
            H[6,6]+=1/P['A_SIG']**2; H[7,7]+=1/P['B_SIG']**2; g[6]+=a/P['A_SIG']**2; g[7]+=b/P['B_SIG']**2
            if n<20: break
            d=np.linalg.solve(H+lam*np.diag(np.diag(H)+1e-6)+1e-9*np.eye(8),-g)
            Rn=R@Exp(d[:3]); pn=p+d[3:6]; an=a+d[6]; bn=b+d[7]
            En=0
            for (kf,uu,vv,Ih,wg,okh,rho) in pre:
                m=len(rho)
                rr,w,ok=residuals(Kl,uu,vv,Ih,wg,okh,rho,np.broadcast_to(kf.R,(m,3,3)),np.broadcast_to(kf.p,(m,3)),np.full(m,kf.a),np.full(m,kf.b),tg,np.broadcast_to(Rn,(m,3,3)),np.broadcast_to(pn,(m,3)),np.full(m,an),np.full(m,bn),jac=False)
                En+=0.5*np.sum(wg*ok*hubE(rr))
            rn_=Log(Rp.T@Rn); En=En/P['VIS_SIG']**2+0.5*(an*an/P['A_SIG']**2+bn*bn/P['B_SIG']**2)+0.5*rn_@rn_/sr**2+0.5*(pn-pp0)@(pn-pp0)/sp**2
            Eold=E+0.5*(a*a/P['A_SIG']**2+b*b/P['B_SIG']**2)
            if En<Eold: R,p,a,b=Rn,pn,an,bn; lam=max(lam*0.3,1e-6)
            else: lam*=5
            if np.abs(d).max()<1e-6: break
    return R,p,a,b
# ---------------------------------------------------------------- window / BA
def hubE(r): H=P['HUBER']; a=np.abs(r); return np.where(a<H,r*r,2*H*a-H*H)
class KF:
    def __init__(s,fr): s.fr=fr; s.u=np.zeros(0); s.v=np.zeros(0); s.rho=np.zeros(0); s.rho0=np.zeros(0); s.alive=np.zeros(0,bool); s.bg=np.zeros(3)
class Prior:
    def __init__(s): s.ids=[]; s.H=None; s.g=None; s.x0=None
def kf_state(k): return dict(R=k.fr.R.copy(),p=k.fr.p.copy(),a=k.fr.a,b=k.fr.b,bg=k.bg.copy())
class BA:
    def __init__(s,fl): s.fl=fl; s.kfs=[]; s.prior=None; s.dbg={}; s.pf=None
    def gauge_prior(s):
        pr=Prior(); k=s.kfs[0]; D=11
        H=np.zeros((D,D)); H[:3,:3]=np.eye(3)*1e12; H[3:6,3:6]=np.eye(3)*1e10; H[6,6]=1/0.01**2; H[7,7]=1/1.0**2; H[8:,8:]=np.eye(3)/P['BG_SIG0']**2
        pr.H=H; pr.g=np.zeros(D); pr.x0=[kf_state(k)]; pr.ids=[id(k)]; s.prior=pr
    def new_state(s):
        return (np.array([k.fr.R for k in s.kfs]),np.array([k.fr.p for k in s.kfs]),np.array([k.fr.a for k in s.kfs]),np.array([k.fr.b for k in s.kfs]),np.array([k.bg for k in s.kfs]),[k.rho.copy() for k in s.kfs])
    def prep(s):
        fl=s.fl; s.alive_idx=[]; s.hp=[]
        for i,k in enumerate(s.kfs):
            idx=np.where(k.alive)[0]; s.alive_idx.append(idx)
            uu,vv,Ih,wg,okh=host_patch(k.fr,k.u[idx],k.v[idx],fl.K,0); s.hp.append((uu,vv,Ih,wg,okh))
        s.gyro=[];s.gyro_bg=[]
        for i in range(len(s.kfs)-1):
            bg=s.kfs[i].bg.copy(); s.gyro_bg.append(bg); s.gyro.append(fl.preint(s.kfs[i].fr.idx,s.kfs[i+1].fr.idx,bg))
    def lin(s,st,jac=True,marg=False):
        fl=s.fl; nk=len(s.kfs); Rs,ps,As,Bs,BGs,rhos=st; K=fl.K
        cat=lambda L: np.concatenate(L) if L else np.zeros(0)
        hid=[];uu=[];vv=[];Ih=[];wg=[];okh=[];rho=[];rho0=[]
        for i,k in enumerate(s.kfs):
            idx=s.alive_idx[i]
            if len(idx)==0: continue
            hid.append(np.full(len(idx),i)); uu.append(s.hp[i][0]); vv.append(s.hp[i][1]); Ih.append(s.hp[i][2]); wg.append(s.hp[i][3]); okh.append(s.hp[i][4]); rho.append(rhos[i][idx]); rho0.append(k.rho0[idx])
        if not hid: return None
        hid=np.concatenate(hid); uu=np.concatenate(uu); vv=np.concatenate(vv); Ih=np.concatenate(Ih); wg=np.concatenate(wg); okh=np.concatenate(okh); rho=np.concatenate(rho); rho0=np.concatenate(rho0)
        n=len(hid)
        tg=np.tile(np.arange(nk-1),(n,1)); tg=tg+(tg>=hid[:,None]); m=n*(nk-1)
        hp=np.repeat(hid,nk-1); tp=tg.reshape(-1); pp=np.repeat(np.arange(n),nk-1)
        Rh_=Rs[hp]; ph_=ps[hp]; ah_=As[hp]; bh_=Bs[hp]; Rt_=Rs[tp]; pt_=ps[tp]; at_=As[tp]; bt_=Bs[tp]
        r=np.zeros((m,NP)); w=np.zeros((m,NP)); wb=np.zeros((m,NP))
        if jac: Jh=np.zeros((m,NP,8)); Jt=np.zeros((m,NP,8)); dr=np.zeros((m,NP))
        a_=lambda x:x[pp]
        for t in range(nk):
            sel=np.where(tp==t)[0]
            if len(sel)==0: continue
            pps=pp[sel]
            out=residuals(K,uu[pps],vv[pps],Ih[pps],wg[pps],okh[pps],rho[pps],Rh_[sel],ph_[sel],ah_[sel],bh_[sel],s.kfs[t].fr.pyr[0],Rt_[sel],pt_[sel],at_[sel],bt_[sel],jac=jac)
            if jac: r[sel],w[sel],ok,Jh[sel],Jt[sel],dr[sel]=out
            else: r[sel],w[sel],ok=out
            wb[sel]=wg[pps]*ok
        if marg: msk=(hp==0)[:,None]; w=w*msk; wb=wb*msk
        sg2=P['VIS_SIG']**2/P['VIS_DISC']
        Ev=0.5*np.sum(wb*hubE(r))/sg2
        D=11*nk; Eg=0
        if jac: H=np.zeros((D,D)); g=np.zeros(D)
        for i in range(nk-1):
            if marg and i>0: break
            f1,f2=s.kfs[i].fr.idx,s.kfs[i+1].fr.idx; dR,Jb=s.gyro[i]
            db=BGs[i]-s.gyro_bg[i]; dRb=dR@Exp(Jb@db)
            rg=Log(dRb.T@Rs[i].T@Rs[i+1]); sig=P['GYRO_SIG_S']*np.sqrt(10*(f2-f1))*P['GYRO_INFL']
            rw=BGs[i+1]-BGs[i]; sbw=P['BW']*np.sqrt(0.05*(f2-f1))
            Eg+=0.5*(rg@rg)/sig**2+0.5*(rw@rw)/sbw**2
            if jac:
                a=11*i; b_=11*(i+1)
                Jr=np.zeros((3,D)); Jr[:,a:a+3]=-dRb.T; Jr[:,b_:b_+3]=np.eye(3); Jr[:,a+8:a+11]=-Jb
                H+=Jr.T@Jr/sig**2; g+=Jr.T@rg/sig**2
                Jw=np.zeros((3,D)); Jw[:,b_+8:b_+11]=np.eye(3); Jw[:,a+8:a+11]=-np.eye(3)
                H+=Jw.T@Jw/sbw**2; g+=Jw.T@rw/sbw**2
        if P['FREL'] and s.pf is not None:
            for i in range(nk-1):
                if marg and i>0: break
                f1,f2=s.kfs[i].fr.idx,s.kfs[i+1].fr.idx; df=s.pf[f2]-s.pf[f1]; sg=P['SRT0']+P['SRT1']*np.linalg.norm(df)
                rt=(ps[i+1]-ps[i])-df; Eg+=0.5*(rt@rt)/sg**2
                if jac:
                    a=11*i; b_=11*(i+1)
                    for c in range(3): H[a+3+c,a+3+c]+=1/sg**2; H[b_+3+c,b_+3+c]+=1/sg**2; H[a+3+c,b_+3+c]-=1/sg**2; H[b_+3+c,a+3+c]-=1/sg**2
                    g[a+3:a+6]-=rt/sg**2; g[b_+3:b_+6]+=rt/sg**2
        for i in range(nk):
            if marg and i>0: break
            Eg+=0.5*(As[i]**2/P['A_SIG']**2+Bs[i]**2/P['B_SIG']**2)
            if jac: H[11*i+6,11*i+6]+=1/P['A_SIG']**2; H[11*i+7,11*i+7]+=1/P['B_SIG']**2; g[11*i+6]+=As[i]/P['A_SIG']**2; g[11*i+7]+=Bs[i]/P['B_SIG']**2
        sp=np.maximum(P['RHO_PRIOR_REL']*rho0,1e-3)
        Ep=0.5*np.sum(((rho-rho0)/sp)**2)
        pr=s.prior
        if pr is not None and pr.H is not None:
            mi=len(pr.ids); dx=np.zeros(11*mi); slot=[]; ids=[id(k) for k in s.kfs]
            for j,kid in enumerate(pr.ids):
                i=ids.index(kid); slot.append(i); x0=pr.x0[j]
                dx[11*j:11*j+3]=Log(x0['R'].T@Rs[i]); dx[11*j+3:11*j+6]=ps[i]-x0['p']; dx[11*j+6]=As[i]-x0['a']; dx[11*j+7]=Bs[i]-x0['b']; dx[11*j+8:11*j+11]=BGs[i]-x0['bg']
            Eg+=0.5*dx@pr.H@dx+pr.g@dx
            if jac:
                ix=np.concatenate([np.arange(11*i,11*i+11) for i in slot]); H[np.ix_(ix,ix)]+=pr.H; g[ix]+=pr.g+pr.H@dx
        E=Ev+Eg+Ep
        if not jac: return E
        if P['FIXP']:
            for i in range(nk): H[11*i+3:11*i+6,11*i+3:11*i+6]+=np.eye(3)*1e12
        w8=(w/sg2).reshape(-1)
        Jf=np.zeros((m,NP,8*nk))
        for h in range(nk):
            sel=np.where(hp==h)[0]
            if len(sel): Jf[sel,:,8*h:8*h+8]=Jh[sel]
        for t in range(nk):
            sel=np.where(tp==t)[0]
            if len(sel): Jf[sel,:,8*t:8*t+8]+=Jt[sel]
        Jf=Jf.reshape(m*NP,8*nk); rv=r.reshape(-1); drv=dr.reshape(-1)
        JW=Jf*w8[:,None]
        Hff=JW.T@Jf; gf=JW.T@rv
        ppn=(nk-1)*NP
        Hpp=(w8*drv*drv).reshape(n,ppn).sum(1)+1/sp**2; gpp=(w8*drv*rv).reshape(n,ppn).sum(1)+(rho-rho0)/sp**2
        Hfp=(JW*drv[:,None]).reshape(n,ppn,8*nk).sum(1)
        emb=np.concatenate([np.arange(11*i,11*i+8) for i in range(nk)])
        H[np.ix_(emb,emb)]+=Hff; g[emb]+=gf
        s.pt=dict(Hpp=Hpp,gp=gpp,Hfp=Hfp,emb=emb,n=n,hid=hid)
        s.res=dict(r=r,wb=wb,pp=pp,hid=hid,n=n)
        return E,H,g
    def solve(s,iters=None):
        nk=len(s.kfs); iters=iters or P['BA_ITERS']; st=s.new_state(); s.prep()
        out=s.lin(st)
        if out is None: return
        E,H,g=out; lam=1e-4; s.dbg['E0']=E
        for it in range(iters):
            pt=s.pt; Hpp=pt['Hpp']; emb=pt['emb']; Hfp=pt['Hfp']; Dm=11*nk
            Hfp_s=Hfp/Hpp[:,None]; Hs=H.copy(); gs=g.copy()
            Hs[np.ix_(emb,emb)]-=Hfp.T@Hfp_s; gs[emb]-=Hfp_s.T@pt['gp']
            try: d=np.linalg.solve(Hs+lam*np.diag(np.diag(Hs)+1e-6)+1e-9*np.eye(Dm),-gs)
            except np.linalg.LinAlgError: lam*=10; continue
            drho=-(pt['gp']+Hfp@d[emb])/Hpp
            Rs,ps,As,Bs,BGs,rhos=st; dd=d.reshape(nk,11)
            Rn=np.array([Rs[i]@Exp(dd[i,:3]) for i in range(nk)]); rn=[x.copy() for x in rhos]; off=0
            for i in range(nk):
                idx=s.alive_idx[i]; rn[i][idx]=np.clip(rhos[i][idx]+drho[off:off+len(idx)],1e-4,20.0); off+=len(idx)
            stn=(Rn,ps+dd[:,3:6],As+dd[:,6],Bs+dd[:,7],BGs+dd[:,8:11],rn)
            En=s.lin(stn,jac=False)
            if En<E:
                st=stn; lam=max(lam*0.3,1e-7); dE=E-En; E,H,g=s.lin(st)
                if np.abs(d).max()<1e-7 or dE<1e-4*abs(E): break
            else:
                lam*=6
                if lam>1e6: break
        Rs,ps,As,Bs,BGs,rhos=st
        for i,k in enumerate(s.kfs): k.fr.R=Rs[i]; k.fr.p=ps[i]; k.fr.a=As[i]; k.fr.b=Bs[i]; k.bg=BGs[i]; k.rho=rhos[i]
        s.dbg['E']=E
    def marginalize_oldest(s):
        nk=len(s.kfs); st=s.new_state(); s.prep(); out=s.lin(st,marg=True)
        if out is None: s.kfs.pop(0); s.prior=None; return
        E,H,g=out; pt=s.pt; emb=pt['emb']; Hfp=pt['Hfp']; Hpp=pt['Hpp']
        Hfp_s=Hfp/Hpp[:,None]; Hs=H.copy(); gs=g.copy(); Hs[np.ix_(emb,emb)]-=Hfp.T@Hfp_s; gs[emb]-=Hfp_s.T@pt['gp']
        Hmm=Hs[:11,:11]+1e-9*np.eye(11); Hrm=Hs[11:,:11]; Hi=np.linalg.inv(Hmm)
        Hn=Hs[11:,11:]-Hrm@Hi@Hrm.T; gn=gs[11:]-Hrm@Hi@gs[:11]; Hn=0.5*(Hn+Hn.T)
        pr=Prior(); pr.ids=[id(k) for k in s.kfs[1:]]; pr.H=Hn; pr.g=gn; pr.x0=[kf_state(k) for k in s.kfs[1:]]
        s.prior=pr; s.kfs.pop(0)
# ---------------------------------------------------------------- front end
def select_points(fr,n=None,cell=32,margin=10):
    n=n or P['NPTS']; c=fr.pyr[0]; gm=np.sqrt(c[...,1]**2+c[...,2]**2); Hh,Ww=gm.shape
    gm=cv2.blur(gm,(3,3)); gm[:margin]=0; gm[-margin:]=0; gm[:,:margin]=0; gm[:,-margin:]=0
    pts=[]
    for y0 in range(0,Hh,cell):
        for x0 in range(0,Ww,cell):
            blk=gm[y0:y0+cell,x0:x0+cell]; j=np.argmax(blk); yy,xx=divmod(j,blk.shape[1])
            if blk[yy,xx]>=P['GRADTH']: pts.append((blk[yy,xx],x0+xx,y0+yy))
    pts.sort(reverse=True); pts=pts[:n]
    return np.array([p[1] for p in pts],float),np.array([p[2] for p in pts],float)
def scan_depth(fl,kf,refs,rho_c):
    """per-point inverse-depth init by brute-force photometric scan against reference frames. returns rho, ok"""
    n=len(kf.u); K=P['SCAN_K']; cands=rho_c*np.exp(np.linspace(-np.log(P['SCAN_RANGE']),np.log(P['SCAN_RANGE']),K))
    uu,vv,Ih,wg,okh=host_patch(kf.fr,kf.u,kf.v,fl.K,0)
    cost=np.zeros((n,K)); cnt=np.zeros((n,K))
    rep=lambda x:np.repeat(x,K,axis=0)
    for fr in refs:
        m=n*K
        r,w,ok=residuals(fl.K,rep(uu),rep(vv),rep(Ih),rep(wg),rep(okh),np.tile(cands,n),np.broadcast_to(kf.fr.R,(m,3,3)),np.broadcast_to(kf.fr.p,(m,3)),np.full(m,kf.fr.a),np.full(m,kf.fr.b),fr.pyr[0],np.broadcast_to(fr.R,(m,3,3)),np.broadcast_to(fr.p,(m,3)),np.full(m,fr.a),np.full(m,fr.b),jac=False)
        c=(wg.repeat(K,0)*(ok&okh.repeat(K,0))*np.minimum(r*r,30.0**2)).sum(1).reshape(n,K); cn=(ok&okh.repeat(K,0)).sum(1).reshape(n,K)
        cost+=c; cnt+=cn
    valid=cnt>=len(refs)*NP*0.9
    cost=np.where(valid,cost/np.maximum(cnt,1),1e9)
    j=np.argmin(cost,1); best=cost[np.arange(n),j]; med=np.median(np.where(valid,cost,np.nan),1) if False else np.array([np.median(c[v]) if v.any() else 1e9 for c,v in zip(cost,valid)])
    good=(best<0.6*med)&(j>0)&(j<K-1)&(best<400)
    return cands[j],good
def est_path(f,rep=0):
    import glob
    p=glob.glob(f'/data/backups/rganapa/Sebastian/gen3/evals/do_ctl_r{rep}/pool61/*/{f}/report/logs/*/estimate.tum')
    return p[0]
def run(f,tag='v0',maxf=None,verbose=False):
    t0=time.time(); fl=Flight(f,P['HALF']); N=fl.N if not maxf else min(maxf,fl.N); L=P['LVL']
    frames={}; ba=BA(fl)
    pf=None; ba.pf=None
    if P['FILT']: pf=(fl.gt[:,:3].copy() if P['GTPOS'] else np.loadtxt(est_path(f))[:,1:4]); pf=np.vstack([pf,np.repeat(pf[-1:],N+5,0)]); ba.pf=pf
    fr=Frame(0,pyramid(fl.img(0),L),np.eye(3),np.zeros(3) if pf is None else pf[0]); frames[0]=fr
    kf=KF(fr); kf.u,kf.v=select_points(fr); kf.rho=np.full(len(kf.u),P['RHO_INF'] if P['FILT'] else P['RHO0']); kf.rho0=kf.rho.copy(); kf.alive=np.ones(len(kf.u),bool)
    ba.kfs=[kf]; ba.gauge_prior()
    Rout=np.zeros((N,3,3)); Rout[0]=np.eye(3); Pout=np.zeros((N,3)); hl=np.zeros(N); nbad=np.zeros(N); last_kf=0; prev=fr; vel=np.zeros(3); bgc=np.zeros(3); Rgyro=np.eye(3)
    for t in range(1,N):
        img=fl.img(t); fr=Frame(t,pyramid(img,L),prev.R,prev.p,prev.a,prev.b)
        dR=fl.dRf[t-1]@Exp(fl.Jf[t-1]@bgc); Rpred=prev.R@dR
        win=[(k.fr,k.u,k.v,k.rho,k.alive) for k in ba.kfs[-P['TRK_NKF']:]]
        if P['FILT'] and P['FREL']:
            kl=ba.kfs[-1].fr; dpf=pf[t]-pf[kl.idx]; p0=kl.p+dpf; R,p,a,b=track_frame(fl,fr,win,fl.K,Rpred,p0,prev.a,prev.b,sp=P['SRT0']+P['SRT1']*np.linalg.norm(dpf))
        elif P['FILT']: R,p,a,b=track_frame(fl,fr,win,fl.K,Rpred,pf[t],prev.a,prev.b,sp=1e-6); p=pf[t].copy()
        else: R,p,a,b=track_frame(fl,fr,win,fl.K,Rpred,prev.p+vel,prev.a,prev.b,sp=max(0.4*np.linalg.norm(vel),P['TR_P_PRIOR']*0.1))
        mis=np.linalg.norm(Log(Rpred.T@R)); hl[t]=mis
        fr.R,fr.p,fr.a,fr.b=R,p,a,b; vel=p-prev.p
        Rtr=R.copy()
        if P.get('ORACLE'): fr.R=q2R(fl.gt[t,3:7]); fr.p=fl.gt[t,:3].copy()
        frames[t]=fr; prev=fr
        if t-last_kf>=P['KF_GAP']:
            if P['FILT'] and len(ba.kfs)==1 and ba.kfs[0].rho0.max()<=P['RHO_INF']+1e-9:
                k0=ba.kfs[0]; refs0=[frames[t-d] for d in (0,3,6) if (t-d) in frames]; r0,g0=scan_depth(fl,k0,refs0,0.1); g0&=(r0<=P['RHOMAX'])
                k0.u,k0.v,k0.rho=k0.u[g0],k0.v[g0],r0[g0]; k0.rho0=k0.rho.copy(); k0.alive=np.ones(len(k0.u),bool)
            kf=KF(fr); kf.u,kf.v=select_points(fr); kf.bg=ba.kfs[-1].bg.copy()
            alive_rho=np.concatenate([k.rho[k.alive] for k in ba.kfs]); rho_c=float(np.median(alive_rho)) if len(alive_rho) else P['RHO0']
            refs=[frames[t-d] for d in (P['KF_GAP'],int(P['KF_GAP']*2/3),int(P['KF_GAP']/3)) if (t-d) in frames][:P['SCAN_REFS']]
            if len(kf.u):
                rho,good=scan_depth(fl,kf,refs,rho_c); good&=(rho<=P['RHOMAX']); kf.u,kf.v,kf.rho=kf.u[good],kf.v[good],rho[good]
            kf.rho0=kf.rho.copy(); kf.alive=np.ones(len(kf.u),bool)
            if len(ba.kfs)==1 and P.get('KILL0'): ba.kfs[0].alive[:]=False
            ba.kfs.append(kf)
            if not P.get('ORACLE'): ba.solve()
            # cull outlier points
            for k in ba.kfs:
                k.alive&=(k.rho>2e-4)&(k.rho<15)
            if len(ba.kfs)>P['NKF']: ba.marginalize_oldest()
            bgc=ba.kfs[-1].bg.copy(); prev=fr; last_kf=t
            if verbose: print(t,'kfs',len(ba.kfs),'npts',[int(k.alive.sum()) for k in ba.kfs],'E',ba.dbg.get('E0'),ba.dbg.get('E'),'bg',np.round(bgc*1e3,2),'%.0fs'%(time.time()-t0),flush=True)
        Rout[t]=fr.R; Pout[t]=fr.p
        if P.get('ORACLE'): Rout[t]=Rtr
        for d in list(frames):
            if d<t-3*P['KF_GAP'] and d%P['KF_GAP']!=0 and True: frames.pop(d)
    return Rout,Pout,hl
def yaw_err(f,Rout):
    """returns per-frame (rot err rad, yaw err rad signed about up) vs GT. world=cam0"""
    fl_=json.load(open(CD+f'{f}/meta.json')); Rbc=np.array(fl_['T_body_cam'])[:3,:3]
    I=np.loadtxt(CD+f'{f}/imu.csv',delimiter=','); up=I[:20,4:7].mean(0)@Rbc; up/=np.linalg.norm(up)
    G=np.loadtxt(CD+f'{f}/gt_rel.tum')[:,1:8]; n=len(Rout); re=np.zeros(n); ye=np.zeros(n)
    for k in range(n):
        e=Log(Rout[k]@q2R(G[k,3:7]).T); re[k]=np.linalg.norm(e); ye[k]=e@up
    return re,ye
if __name__=='__main__':
    f=sys.argv[1]; tag=sys.argv[2] if len(sys.argv)>2 else 'v0'; maxf=int(sys.argv[3]) if len(sys.argv)>3 else None
    for kv in sys.argv[4:]:
        k,v=kv.split('='); P[k]=type(P[k])(float(v)) if not isinstance(P[k],int) else int(float(v))
    Rout,Pout,hl=run(f,tag,maxf,verbose=(os.environ.get('V')=='1'))
    os.makedirs(R_+f'dso_orient/out/{tag}',exist_ok=True)
    np.savez(R_+f'dso_orient/out/{tag}/{f}.npz',R=Rout,p=Pout,hl=hl)
    re,ye=yaw_err(f,Rout); n=len(Rout)
    print(f,'rot err deg @10/30/60s:',[round(np.degrees(re[min(n-1,i)]),2) for i in (200,600,1199)],'yaw',[round(np.degrees(ye[min(n-1,i)]),2) for i in (200,600,1199)])
