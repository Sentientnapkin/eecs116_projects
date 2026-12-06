"""run_vi.py TAG REP FLIGHT... (env: CKPT=stock HEADS=0 DROP=0 VI=1 SIGP=..) : causal tightly-coupled DPVO-VI.  Output vi_<TAG>/<F>_r<REP>.npz : pos[N,3] (metric c2w, cam0 frame), q[N,4], mode[N] (0=sf80 bootstrap/fallback,1=VI), chi2, res, ms."""
import sys,os,json,time,glob,numpy as np,cv2,torch
torch.set_grad_enabled(False)
H='/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi/'; Cd='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
sys.path.insert(0,H); sys.path.insert(0,Cd+'ext/dpvo')
from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.lietorch import SE3
from dpvo import fastba
from dpvo import projective_ops as pops
from dpvo.ba import pose_retr, disp_retr, block_matmul
import torch.nn.functional as F
from h1net import H1Net, gyro_init, mat2quat
import vi as V
tag,rep=sys.argv[1],int(sys.argv[2]); flights=sys.argv[3:]
E=os.environ.get; CKPT=E('CKPT','stock'); HEADS=int(E('HEADS','0')); DROP=float(E('DROP','0')); PRM=json.loads(E('PRM','{}')); NIT=int(E('NIT','2')); TBOOT=int(E('TBOOT','20')); BGINIT=int(E('BGINIT','1')); SIG80=float(E('SIG80','0.08')); RHO0=float(E('RHO0','0.2')); SC80=float(E('SC80','0')); LBOOT=float(E('LBOOT','0')); KAPPA=float(E('KAPPA','0.1')); GAM=float(E('GAM','0.998'))
O=H+f'vi_{tag}/'; os.makedirs(O,exist_ok=True)
def sf80_est(f,r):
    p=glob.glob(f'/data/backups/rganapa/Sebastian/gen3/evals/h1_null_r{r}/pool61/*/{f}/report/logs/*/estimate.tum')[0]; return np.loadtxt(p)[:,1:8]
class VIDPVO(DPVO):
    def setup(self,imu,P80):
        self.imu=imu; self.P80=P80; self.st=V.VIState(imu,PRM); self.boot_try=0; self.stats=dict(chi2=np.nan,res=np.nan)
    def c2w(self,k):
        M=SE3(self.pg.poses_[k].view(1,1,7)).inv().matrix()[0,0].double().cpu().numpy(); return M[:3,:3],M[:3,3]
    def bootstrap(self,i):
        n=self.n; ts=[int(self.pg.tstamps_[k]) for k in range(n)]; K=n
        Rs=[];ps=[]
        for k in range(n): R,p=self.c2w(k); Rs.append(R); ps.append(p)
        zeros=np.zeros(3); nU=3*K+4; A=[];b=[];wt=[]
        # gyro bias from DPVO-vs-gyro rotation mismatch: Log(dR^T Rrel) ~ JR bg
        AA=[];bb=[]
        for a in range(K-1):
            c=self.imu.preint(ts[a],ts[a+1],zeros,zeros); rel=Rs[a].T@Rs[a+1]; AA.append(c['JR']); bb.append(V.Log(c['dR'].T@rel))
        bg0=np.linalg.lstsq(np.vstack(AA),np.concatenate(bb),rcond=None)[0] if BGINIT else zeros.copy()
        if np.linalg.norm(bg0)>0.2: bg0=zeros.copy()
        self.st.bg=bg0.copy(); self.st.bgref=bg0.copy(); zeros_b=bg0
        for a in range(K-1):
            c=self.imu.preint(ts[a],ts[a+1],zeros_b,zeros); dt=c['dt']; sig=self.st.pair_sig(dt); Ri=Rs[a]
            for ax in range(3):
                r=np.zeros(nU); r[3*K+3]=(ps[a+1]-ps[a])[ax]; r[3*a+ax]=-dt; r[3*K+ax]=-0.5*dt*dt; A.append(r/sig[6+ax]); b.append((Ri@c['dp'])[ax]/sig[6+ax])
                r=np.zeros(nU); r[3*(a+1)+ax]=1; r[3*a+ax]=-1; r[3*K+ax]=-dt; A.append(r/sig[3+ax]); b.append((Ri@c['dv'])[ax]/sig[3+ax])
        for k in range(1,K):   # sf80 position rows: s*p_k = P80[ts_k]
            for ax in range(3):
                r=np.zeros(nU); r[3*K+3]=ps[k][ax]; A.append(r/SIG80); b.append(self.P80[ts[k],ax]/SIG80)
        for a in range(K):     # weak gravity prior from mean specific force: g ~ -R f
            i0=np.searchsorted(self.imu.t,self.imu.T[ts[a]]+1e-7,'right'); f=self.imu.a[max(0,i0-10):i0+1].mean(0); gp=-Rs[a]@f
            for ax in range(3):
                r=np.zeros(nU); r[3*K+ax]=1; A.append(r/3.0); b.append(gp[ax]/3.0)
        A=np.array(A); b=np.array(b); x=np.linalg.lstsq(A,b,rcond=None)[0]
        s=x[3*K+3]; g=x[3*K:3*K+3]
        if not np.isfinite(s) or s<=0.05 or s>50: return False
        if LBOOT>0:
            d80=np.linalg.norm(self.P80[ts[-1]]-self.P80[ts[0]]); dd=np.linalg.norm(ps[-1]-ps[0])
            if dd>1e-6 and d80>0.3 and not (1/LBOOT<(s*dd/d80)<LBOOT): return False
        # scale state
        self.st.rho=float(np.log(s)); self.st.rho_hat=self.st.rho; self.st.Lam=1/RHO0**2
        self.st.g=g/np.linalg.norm(g)*V.G0
        for a in range(K): self.st.vel[ts[a]]=x[3*a:3*a+3].copy()
        self.st.on=True; self.boot=dict(frame=i,scale=float(s),g=self.st.g.tolist()); return True
    def imu_init_pose(self,i):
        st=self.st; n=self.n; last=int(self.pg.tstamps_[n-1]); c=self.imu.preint(last,i,st.bg,st.ba)
        R,p=self.c2w(n-1); p=p*np.exp(st.rho); v=st.vel[last]; dbg=st.bg-c['bg0']; dba=st.ba-c['ba0']
        dR=c['dR']@V.Exp(c['JR']@dbg); dv=c['dv']+c['Jvg']@dbg+c['Jva']@dba; dp=c['dp']+c['Jpg']@dbg+c['Jpa']@dba; dt=c['dt']
        Rn=R@dR; vn=v+st.g*dt+R@dv; pn=p+v*dt+0.5*st.g*dt*dt+R@dp
        st.vel[i]=vn; Rw=Rn.T; t=-Rw@(pn*np.exp(-st.rho))
        return torch.tensor(np.concatenate([t,mat2quat(Rw)]),dtype=torch.float,device='cuda')
    def vi_ba(self,target,weight):
        n=self.n; t0=max(n-cfg.OPTIMIZATION_WINDOW,1); nf=n-t0; st=self.st
        ts=[int(self.pg.tstamps_[k]) for k in range(t0-1,n)]; K=len(ts)
        poses=SE3(self.pg.poses_[:n].view(1,n,7).clone()); bounds=[-64,-64,160+64,120+64]
        for it in range(NIT):
            S,y,aux=V.ba_parts(poses,self.patches,self.intrinsics,target,weight,1e-4,self.pg.ii,self.pg.jj,self.pg.kk,bounds,t0)
            M=poses.inv().matrix()[0,t0-1:n].double().cpu().numpy(); Rc=M[:,:3,:3]; pc=M[:,:3,3]
            Hm,bm,chi2,Lp=V.imu_system(st,ts,Rc,pc,nf,t0)
            nv=6*nf; Sd=S.double().cpu().numpy(); yd=y.double().cpu().numpy()
            Hm[:nv,:nv]+=Sd; bm[:nv]+=yd; d=np.zeros(len(bm)); d[:nv]=10.0+1e-4*np.diag(Sd); d[nv:]=1e-6; Hnp=Hm.copy(); Hnp[-1,-1]-=Lp; Hm[np.arange(len(bm)),np.arange(len(bm))]+=d
            dx=np.linalg.solve(Hm,bm); dX=torch.tensor(dx[:nv],dtype=torch.float,device='cuda').view(1,nf,6)
            Ei=aux['E']; Q=aux['Q']; w=aux['w']
            dZ=Q*(w-block_matmul(Ei.permute(0,2,1,4,3),dX.view(1,nf,1,6,1)).squeeze(-1))
            xx,yy,dd=self.patches.unbind(dim=2); dd=disp_retr(dd,dZ.view(1,-1,1,1),aux['kx']).clamp(min=1e-3,max=10.0)
            self.pg.patches_.view(1,-1,3,3,3)[:]=torch.stack([xx,yy,dd],dim=2)
            poses=pose_retr(poses,dX,t0+torch.arange(nf,device='cuda'))
            for a,t_ in enumerate(ts): st.vel[t_]=st.vel[t_]+dx[nv+3*a:nv+3*a+3]
            o=nv+3*K; st.bg=st.bg+dx[o:o+3]; st.ba=st.ba+dx[o+3:o+6]; th=dx[o+6:o+9]; st.g=V.Exp(th)@st.g; st.rho=st.rho+dx[-1]
            st.stats=dict(chi2=chi2,res=aux['res'])
        # accumulate scale information: marginal info of rho from the last system without its prior
        Hnp=Hnp+np.diag(d); idx=np.arange(len(bm)-1); Hxx=Hnp[np.ix_(idx,idx)]; hx=Hnp[idx,-1]
        mrho=Hnp[-1,-1]-hx@np.linalg.solve(Hxx,hx); st.Lam=GAM*st.Lam+KAPPA*max(mrho,0); st.rho_hat=st.rho
        self.pg.poses_[:n]=poses.data[0]
    def update(self):
        coords=self.reproject()
        with torch.cuda.amp.autocast(enabled=True):
            corr=self.corr(coords); ctx=self.imap[:,self.pg.kk%(self.M*self.pmem)]
            self.pg.net,(delta,weight,_)=self.network.update(self.pg.net,ctx,corr,None,self.pg.ii,self.pg.jj,self.pg.kk)
        lmbda=torch.as_tensor([1e-4],device='cuda'); weight=weight.float(); target=coords[...,self.P//2,self.P//2]+delta.float()
        self.pg.target=target; self.pg.weight=weight
        try:
            if self.st.on and self.is_initialized: self.vi_ba(target,weight)
            else:
                t0=self.n-self.cfg.OPTIMIZATION_WINDOW if self.is_initialized else 1; t0=max(t0,1)
                fastba.BA(self.poses,self.patches,self.intrinsics,target,weight,lmbda,self.pg.ii,self.pg.jj,self.pg.kk,t0,self.n,M=self.M,iterations=2,eff_impl=False)
        except Exception as ex: print('BA fail',repr(ex)[:200])
    def __call__(self,tstamp,image,intrinsics):
        image=2*(image[None,None]/255.0)-0.5
        with torch.cuda.amp.autocast(enabled=self.cfg.MIXED_PRECISION):
            if HEADS: fmap,gmap,imap,patches,_,coords,_,_=self.network.patchify2(image,self.cfg.PATCHES_PER_FRAME,'infer',use_drop=DROP>0); clr=torch.zeros(1,coords.shape[1],3,device='cuda')
            else: fmap,gmap,imap,patches,_,clr=self.network.patchify(image,patches_per_image=self.cfg.PATCHES_PER_FRAME,centroid_sel_strat=self.cfg.CENTROID_SEL_STRAT,return_color=True)
        self.tlist.append(tstamp); self.pg.tstamps_[self.n]=self.counter; self.pg.intrinsics_[self.n]=intrinsics/self.RES
        clr=(clr[0,:,[2,1,0]]+0.5)*(255.0/2); self.pg.colors_[self.n]=clr.to(torch.uint8)
        self.pg.index_[self.n+1]=self.n+1; self.pg.index_map_[self.n+1]=self.m+self.M
        if self.n>1:
            if self.st.on: self.pg.poses_[self.n]=self.imu_init_pose(tstamp)
            else:
                P1=SE3(self.pg.poses_[self.n-1]); P2=SE3(self.pg.poses_[self.n-2]); *_,a,b,c=[1]*3+self.tlist; fac=(c-b)/(b-a)
                xi=self.cfg.MOTION_DAMPING*fac*(P1*P2.inv()).log(); self.pg.poses_[self.n]=(SE3.exp(xi)*P1).data
        patches[:,:,2]=torch.rand_like(patches[:,:,2,0,0,None,None])
        if self.is_initialized: s=torch.median(self.pg.patches_[self.n-3:self.n,:,2]); patches[:,:,2]=s
        self.pg.patches_[self.n]=patches
        self.imap_[self.n%self.pmem]=imap.squeeze(); self.gmap_[self.n%self.pmem]=gmap.squeeze()
        self.fmap1_[:,self.n%self.mem]=F.avg_pool2d(fmap[0],1,1); self.fmap2_[:,self.n%self.mem]=F.avg_pool2d(fmap[0],4,4)
        self.counter+=1
        if self.n>0 and not self.is_initialized:
            if self.motion_probe()<2.0: self.pg.delta[self.counter-1]=(self.counter-2,SE3.Identity(1,device='cuda')[0]); return
        self.n+=1; self.m+=self.M
        self.append_factors(*self._DPVO__edges_forw()); self.append_factors(*self._DPVO__edges_back())
        if self.n==8 and not self.is_initialized:
            self.is_initialized=True
            for itr in range(12): self.update()
        elif self.is_initialized:
            if not self.st.on and tstamp>=TBOOT and self.boot_try<40:
                self.boot_try+=1; self.bootstrap(tstamp)
            self.update(); self.keyframe()
for f in flights:
    of=O+f+f'_r{rep}.npz'
    if os.path.exists(of): continue
    torch.manual_seed(rep); np.random.seed(rep)
    m=json.load(open(Cd+f'data/{f}/meta.json')); cfg.merge_from_file(Cd+'ext/dpvo/config/default.yaml'); cfg.BUFFER_SIZE=1300
    T=np.loadtxt(Cd+f'data/{f}/times.txt'); intr=torch.tensor([m['fx'],m['fy'],m['cx'],m['cy']],dtype=torch.float).cuda()
    net=H1Net(heads=bool(HEADS))
    if CKPT=='stock': net.load_base(Cd+'ext/weights/dpvo.pth')
    else: net.load_state_dict(torch.load(CKPT,map_location='cpu'),strict=False)
    slam=DPVO.__new__(VIDPVO); VIDPVO.__init__(slam,cfg,net,ht=480,wd=640,viz=False); P80=sf80_est(f,rep); slam.setup(V.IMU(f),P80[:,:3]); slam.boot=None
    N=len(T); pos=P80[:,:3].copy(); q=P80[:,3:7].copy(); mode=np.zeros(N,np.int8); chi=np.full(N,np.nan,np.float32); res=np.full(N,np.nan,np.float32); ms=np.zeros(N,np.float32); rhoh=np.full(N,np.nan,np.float32); lam_=np.full(N,np.nan,np.float32)
    ptil=np.full((N,3),np.nan)
    for i in range(N):
        g=cv2.imread(Cd+f'data/{f}/images/{i:04d}.png',0); im=torch.from_numpy(np.repeat(g[None],3,0)).cuda()
        torch.cuda.synchronize(); t0=time.time()
        try: slam(i,im,intr)
        except Exception as ex: print('ERR',f,i,repr(ex)[:200]); break
        torch.cuda.synchronize(); ms[i]=(time.time()-t0)*1e3
        if slam.st.on and slam.n>0 and int(slam.pg.tstamps_[slam.n-1])==i:
            R_,p_=slam.c2w(slam.n-1); ptil[i]=p_
            if SC80>0 and i>=100 and i%5==0 and not np.isnan(ptil[i-100:i+1:5]).any():
                a_=ptil[i-100:i+1:5]; b_=P80[i-100:i+1:5,:3]; La=np.linalg.norm(np.diff(a_,axis=0),axis=1).sum(); Lb=np.linalg.norm(np.diff(b_,axis=0),axis=1).sum()
                if Lb>3.0 and La>1e-6:
                    rm=np.log(Lb/La); w_=1/SC80**2; st_=slam.st; st_.rho_hat=(st_.Lam*st_.rho_hat+w_*rm)/(st_.Lam+w_); st_.Lam+=w_
            R,p=slam.c2w(slam.n-1); pos[i]=p*np.exp(slam.st.rho); q[i]=mat2quat(R); mode[i]=1; chi[i]=slam.st.stats['chi2']; res[i]=slam.st.stats['res']; rhoh[i]=slam.st.rho; lam_[i]=slam.st.Lam
    np.savez(of,pos=pos,q=q,mode=mode,chi2=chi,res=res,ms=ms,rho=rhoh,Lam=lam_,boot=json.dumps(slam.boot)); del slam,net; torch.cuda.empty_cache()
