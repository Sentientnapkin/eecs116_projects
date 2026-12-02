"""Loosely-coupled IMU + DPVO relative-pose EKF with stochastic cloning, scale as state. World = camera-0 frame (z fwd). Everything in camera frame."""
import numpy as np, json, sys
from lib import *
G0=9.81
def hat(v): return np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
def Exp(w):
    a=np.linalg.norm(w)
    if a<1e-9: return np.eye(3)+hat(w)
    K=hat(w/a); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def Log(Rm):
    c=(np.trace(Rm)-1)/2; c=min(1,max(-1,c)); a=np.arccos(c)
    v=np.array([Rm[2,1]-Rm[1,2],Rm[0,2]-Rm[2,0],Rm[1,0]-Rm[0,1]])
    if a<1e-7: return 0.5*v
    return v*a/(2*np.sin(a))
def q2R(q):
    x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def R2q(Rm):
    t=np.trace(Rm)
    if t>0: s=np.sqrt(t+1)*2; return np.array([(Rm[2,1]-Rm[1,2])/s,(Rm[0,2]-Rm[2,0])/s,(Rm[1,0]-Rm[0,1])/s,s/4])
    i=np.argmax(np.diag(Rm)); j,k=(i+1)%3,(i+2)%3; s=np.sqrt(Rm[i,i]-Rm[j,j]-Rm[k,k]+1)*2
    q=np.zeros(4); q[i]=s/4; q[3]=(Rm[k,j]-Rm[j,k])/s; q[j]=(Rm[j,i]+Rm[i,j])/s; q[k]=(Rm[k,i]+Rm[i,k])/s; return q
def load(f):
    m=json.load(open(C+f'data/{f}/meta.json')); Rbc=np.array(m['T_body_cam'])[:3,:3]
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=',')
    t=I[:,0]*1e-9; w=I[:,1:4]@Rbc; a=I[:,4:7]@Rbc   # = Rbc^T applied to row vectors
    T=np.loadtxt(C+f'data/{f}/times.txt')
    W=np.load(M+f'dpvo_win/{f}.npy'); init=np.load(M+f'dpvo_win/{f}.init.npy')
    return dict(t=t,w=w,a=a,T=T,W=W,init=init)
def win_poses(row):
    """row [24,8] -> dict frame -> (Rwc,pwc) (camera->world, DPVO units)"""
    d={}
    for r in row:
        if np.isnan(r[0]): continue
        Rcw=q2R(r[4:8]); t=r[1:4]; d[int(r[0])]=(Rcw.T,-Rcw.T@t)
    return d
def preint(S,i,j,bg=np.zeros(3)):
    """IMU preintegration between frames i,j in frame-i coords. S: data dict. returns dR,dv,dp,dt"""
    k0=10*i+10; k1=10*j+10; t=S['t']; dR=np.eye(3); dv=np.zeros(3); dp=np.zeros(3)
    for k in range(k0,k1):
        dt=(t[k+1]-t[k]) if k+1<len(t) else 0.005; f=S['a'][k]; dp+=dv*dt+0.5*dR@f*dt*dt; dv+=dR@f*dt; dR=dR@Exp((S['w'][k]-bg)*dt)
    return dR,dv,dp,0.005*(k1-k0)
def align(S,th):
    """closed-form VI alignment over DPVO window at frame th. returns v_last(world), g(world), s (metric = s*dpvo), pose last"""
    P=win_poses(S['W'][th]); fr=sorted(P)
    K=len(fr); A=[];b=[]
    nU=3*K+4
    for a_,b_ in zip(fr[:-1],fr[1:]):
        dR,dv,dp,dt=preint(S,a_,b_); Ri=P[a_][0]; ia=fr.index(a_); ib=fr.index(b_)
        # s*(pj-pi) - v_i dt - .5 g dt^2 = Ri dp
        for ax in range(3):
            r=np.zeros(nU); r[3*K+3]=(P[b_][1]-P[a_][1])[ax]; r[3*ia+ax]=-dt; r[3*K+ax]=-0.5*dt*dt; A.append(r); b.append((Ri@dp)[ax])
            r=np.zeros(nU); r[3*ib+ax]=1; r[3*ia+ax]=-1; r[3*K+ax]=-dt; A.append(r*1.0); b.append((Ri@dv)[ax])
    A=np.array(A); b=np.array(b); x=np.linalg.lstsq(A,b,rcond=None)[0]
    v=x[3*(K-1):3*K]; g=x[3*K:3*K+3]; s=x[3*K+3]
    return dict(v=v,g=g,s=s,Rwc=P[fr[-1]][0],pd=P[fr[-1]][1],cond=np.linalg.cond(A),nf=K)
N_=25  # err: th0 p3 v6 bg9 ba12 g15 ls18 | clone th(19..21) p(22..24)
def run(f,rep,prm,S=None,G38=None):
    S=S or load(f); G38=g38(f,rep) if G38 is None else G38
    T=S['T']; init=S['init']; n=len(T)
    est=np.array(G38[:,:3]).copy()   # pre-handover: g38 positions
    th=max(int(np.argmax(init)+prm['init_gap']),int(np.argmax(init)+1))
    al=align(S,th)
    i0=int(np.argmax(init))
    for k in range(i0+prm['ka'],th):
        a_=align(S,k)
        if a_['s']>0 and np.isfinite(a_['s']): est[k]=a_['s']*a_['pd']
    if al['s']<=0 or not np.isfinite(al['s']): return est,dict(fail='scale')
    # state
    Rm=al['Rwc'].copy(); p=al['s']*al['pd']; v=al['v'].copy(); bg=np.zeros(3); ba=np.zeros(3)
    g=al['g']*G0/np.linalg.norm(al['g']); ls=np.log(1/al['s']) if 'ls0' not in prm else np.log(1/prm['ls0'][f]); # dpvo = lam*metric
    P=np.zeros((N_,N_)); 
    for sl,sg in ((slice(0,3),prm['p_th']),(slice(3,6),prm['p_p']),(slice(6,9),prm['p_v']),(slice(9,12),0.02),(slice(12,15),0.2),(slice(15,18),prm['p_g']),(slice(18,19),prm['p_ls'])):
        P[sl,sl]=np.eye(sl.stop-sl.start)*sg**2
    cl=None   # (frame, Rc, pc)
    def clone():
        nonlocal P,cl
        P[19:22,:]=P[0:3,:]; P[22:25,:]=P[3:6,:]; P[:,19:22]=P[:,0:3]; P[:,22:25]=P[:,3:6]
        P[19:25,19:25]=P[np.ix_([0,1,2,3,4,5],[0,1,2,3,4,5])]
    Ro=np.eye(3); oo=np.zeros(3); bad_until=-1; need_anchor=False
    est[th]=p; nis=np.full(n,np.nan); hist={th:p.copy()}; cl=(th,Rm.copy(),p.copy()); clone()
    t=S['t']; sgw,sga=prm['sg'],prm['sa']; stats=dict(nupd=0,nrej=0)
    for k in range(th+1,n):
        for s_ in range(10*(k-1)+10,10*k+10):
            dt=(t[s_+1]-t[s_]) if s_+1<len(t) else 0.005; w=S['w'][s_]-bg; fa=S['a'][s_]-ba
            F=np.eye(N_); F[0:3,0:3]=Exp(-w*dt); F[0:3,9:12]=-np.eye(3)*dt
            F[6:9,0:3]=-Rm@hat(fa)*dt; F[6:9,12:15]=-Rm*dt; F[6:9,15:18]=np.eye(3)*dt; F[3:6,6:9]=np.eye(3)*dt
            F[3:6,0:3]=-0.5*Rm@hat(fa)*dt*dt
            acc=Rm@fa+g; p=p+v*dt+0.5*acc*dt*dt; v=v+acc*dt; Rm=Rm@Exp(w*dt)
            Q=np.zeros(N_); Q[0:3]=(sgw*dt)**2; Q[6:9]=(sga*dt)**2; Q[9:12]=(prm['bgrw']**2)*dt; Q[12:15]=(prm['barw']**2)*dt; Q[18]=(prm['lsrw']**2)*dt
            P=F@P@F.T; P[np.arange(N_),np.arange(N_)]+=Q
        Wp=win_poses(S['W'][k]) if k-cl[0]>=1 else {}
        if k-cl[0]>=prm['L'] or (cl[0] not in Wp and k>cl[0]):
            if k in Wp and cl[0] in Wp:
                Rc,pcw=Wp[cl[0]]; Rt,ptw=Wp[k]
                Rm_meas=Rc.T@Rt; t_meas=Rc.T@(ptw-pcw)
                Rbc,pbc=cl[1],cl[2]
                Rct=Rbc.T@Rm; lam=np.exp(ls); u=Rbc.T@(p-pbc)
                rth=Log(Rct.T@Rm_meas); rp=t_meas-lam*u
                H=np.zeros((6,N_)); H[0:3,0:3]=np.eye(3); H[0:3,19:22]=-Rct.T
                H[3:6,3:6]=lam*Rbc.T; H[3:6,22:25]=-lam*Rbc.T; H[3:6,19:22]=lam*hat(u); H[3:6,18]=lam*u
                dtm=np.linalg.norm(t_meas)
                Rn=np.diag([prm['r_th']**2]*3+[(prm['r_ts']*dtm+prm['r_t0'])**2]*3)
                r=np.concatenate([rth,rp]); Sm=H@P@H.T+Rn
                d2=r@np.linalg.solve(Sm,r); nis[k]=d2
                if d2<prm['gate']:
                    Kg=P@H.T@np.linalg.inv(Sm); dx=Kg@r
                    P=(np.eye(N_)-Kg@H)@P; P=0.5*(P+P.T)
                    Rm=Rm@Exp(dx[0:3]); p=p+dx[3:6]; v=v+dx[6:9]; bg=bg+dx[9:12]; ba=ba+dx[12:15]; g=g+dx[15:18]; ls=ls+dx[18]
                    stats['nupd']+=1
                else:
                    stats['nrej']+=1
                    if prm['rob']: bad_until=k+prm['bad_hold']; need_anchor=True
            cl=(k,Rm.copy(),p.copy()); clone()
        if prm['abs'] and k%prm['La']==0 and k>=bad_until:
            Wp2=win_poses(S['W'][k])
            if k in Wp2:
                Rd,pdv=Wp2[k]; lam=np.exp(ls)
                if need_anchor: Ro=Rm@Rd.T; oo=lam*p-Ro@pdv; need_anchor=False; stats['nanch']=stats.get('nanch',0)+1
                Rd=Ro@Rd; pdv=Ro@pdv+oo; sc_=np.linalg.norm(pdv)
                H=np.zeros((6,N_)); H[0:3,0:3]=np.eye(3); H[3:6,3:6]=lam*np.eye(3); H[3:6,18]=lam*p
                r=np.concatenate([Log(Rm.T@Rd),pdv-lam*p])
                Rn=np.diag([prm['a_th']**2]*3+[(prm['a_p0']+prm['a_p1']*sc_)**2]*3); Sm=H@P@H.T+Rn
                if r@np.linalg.solve(Sm,r)<prm['gate']*2:
                    Kg=P@H.T@np.linalg.inv(Sm); dx=Kg@r; P=(np.eye(N_)-Kg@H)@P; P=0.5*(P+P.T)
                    Rm=Rm@Exp(dx[0:3]); p=p+dx[3:6]; v=v+dx[6:9]; bg=bg+dx[9:12]; ba=ba+dx[12:15]; g=g+dx[15:18]; ls=ls+dx[18]
        hist[k]=p.copy()
        if prm.get('gv') and k%prm['gv_every']==0 and k-prm['gv_D']>=th and (k-prm['gv_D']) in hist:
            D=prm['gv_D']; Tw=D*0.05; z=G38[k,:3]-G38[k-D,:3]; hh=p-hist[k-D]
            H=np.zeros((3,N_)); H[:,3:6]=np.eye(3); r=z-hh; Rn=np.eye(3)*(prm['gv_sig']*Tw)**2; Sm=H@P@H.T+Rn
            if r@np.linalg.solve(Sm,r)<prm['gate']:
                Kg=P@H.T@np.linalg.inv(Sm); dx=Kg@r; P=(np.eye(N_)-Kg@H)@P; P=0.5*(P+P.T)
                Rm=Rm@Exp(dx[0:3]); p=p+dx[3:6]; v=v+dx[6:9]; bg=bg+dx[9:12]; ba=ba+dx[12:15]; g=g+dx[15:18]; ls=ls+dx[18]
        est[k]=p
    stats['nis']=nis; stats.update(th=th,s0=al['s'],cond=al['cond'],lam_end=float(np.exp(ls)))
    return est,stats
DEF=dict(rob=0,bad_hold=10,gv=0,gv_D=40,gv_every=10,gv_sig=0.13,abs=0,La=5,a_th=0.01,a_p0=0.05,a_p1=0.01,ka=6,init_gap=40,L=4,sg=0.07,sa=0.28,bgrw=0.0006,barw=0.001,lsrw=0.01,p_th=0.01,p_p=0.05,p_v=0.3,p_g=0.3,p_ls=0.1,r_th=0.003,r_ts=0.03,r_t0=0.002,gate=30)
