# ---------------------------------------------------------------- window / BA
def hubE(r): H=P['HUBER']; a=np.abs(r); return np.where(a<H,r*r,2*H*a-H*H)
class KF:
    def __init__(s,fr): s.fr=fr; s.u=np.zeros(0); s.v=np.zeros(0); s.rho=np.zeros(0); s.rho0=np.zeros(0); s.alive=np.zeros(0,bool); s.bg=np.zeros(3)
class Prior:
    def __init__(s): s.ids=[]; s.H=None; s.g=None; s.x0=None
def kf_state(k): return dict(R=k.fr.R.copy(),p=k.fr.p.copy(),a=k.fr.a,b=k.fr.b,bg=k.bg.copy())
class BA:
    def __init__(s,fl): s.fl=fl; s.kfs=[]; s.prior=None; s.dbg={}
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
def run(f,tag='v0',maxf=None,verbose=False):
    t0=time.time(); fl=Flight(f,P['HALF']); N=fl.N if not maxf else min(maxf,fl.N); L=P['LVL']
    frames={}; ba=BA(fl)
    fr=Frame(0,pyramid(fl.img(0),L),np.eye(3),np.zeros(3)); frames[0]=fr
    kf=KF(fr); kf.u,kf.v=select_points(fr); kf.rho=np.full(len(kf.u),P['RHO0']); kf.rho0=kf.rho.copy(); kf.alive=np.ones(len(kf.u),bool)
    ba.kfs=[kf]; ba.gauge_prior()
    Rout=np.zeros((N,3,3)); Rout[0]=np.eye(3); Pout=np.zeros((N,3)); hl=np.zeros(N); nbad=np.zeros(N); last_kf=0; prev=fr; vel=np.zeros(3); bgc=np.zeros(3); Rgyro=np.eye(3)
    for t in range(1,N):
        img=fl.img(t); fr=Frame(t,pyramid(img,L),prev.R,prev.p,prev.a,prev.b)
        dR=fl.dRf[t-1]@Exp(fl.Jf[t-1]@bgc); Rpred=prev.R@dR
        win=[(k.fr,k.u,k.v,k.rho,k.alive) for k in ba.kfs]
        R,p,a,b=track_frame(fl,fr,win,fl.K,Rpred,prev.p+vel,prev.a,prev.b)
        mis=np.linalg.norm(Log(Rpred.T@R)); hl[t]=mis
        fr.R,fr.p,fr.a,fr.b=R,p,a,b; vel=p-prev.p
        frames[t]=fr; prev=fr
        if t-last_kf>=P['KF_GAP']:
            kf=KF(fr); kf.u,kf.v=select_points(fr); kf.bg=ba.kfs[-1].bg.copy()
            alive_rho=np.concatenate([k.rho[k.alive] for k in ba.kfs]); rho_c=float(np.median(alive_rho)) if len(alive_rho) else P['RHO0']
            refs=[frames[t-d] for d in (P['KF_GAP'],int(P['KF_GAP']*2/3),int(P['KF_GAP']/3)) if (t-d) in frames][:P['SCAN_REFS']]
            if len(kf.u):
                rho,good=scan_depth(fl,kf,refs,rho_c); kf.u,kf.v,kf.rho=kf.u[good],kf.v[good],rho[good]
            kf.rho0=kf.rho.copy(); kf.alive=np.ones(len(kf.u),bool)
            ba.kfs.append(kf)
            ba.solve()
            # cull outlier points
            for k in ba.kfs:
                k.alive&=(k.rho>2e-4)&(k.rho<15)
            if len(ba.kfs)>P['NKF']: ba.marginalize_oldest()
            bgc=ba.kfs[-1].bg.copy(); prev=fr; last_kf=t
            if verbose: print(t,'kfs',len(ba.kfs),'npts',[int(k.alive.sum()) for k in ba.kfs],'E',ba.dbg.get('E0'),ba.dbg.get('E'),'bg',np.round(bgc*1e3,2),'%.0fs'%(time.time()-t0),flush=True)
        Rout[t]=fr.R; Pout[t]=fr.p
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
