"""run_h1.py TAG CKPT HEADS GYRO DROP FLIGHT... : causal H1 DPVO on pool61 flights -> win_<TAG>/<F>.npy ([N,24,8] same format as m1 dpvo_win), .init.npy, .ms.npy (GPU ms/frame).
CKPT 'stock' = c0 dpvo.pth.  HEADS 0/1 (saliency selection + far-drop), GYRO 0/1 (gyro rotation init), DROP = far disparity thr (1/m) or 0."""
import sys,os,json,time,numpy as np,cv2,torch
torch.set_grad_enabled(False)
H='/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi/'; C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
sys.path.insert(0,H); sys.path.insert(0,C+'ext/dpvo')
from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.lietorch import SE3
from dpvo import altcorr, fastba
import torch.nn.functional as F
from h1net import H1Net, gyro_init
STRIDE=int(os.environ.get('STRIDE','1')); INT8=int(os.environ.get('INT8','0'))
tag,ckpt,heads,gyro,drop=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); flights=sys.argv[6:]
O=H+f'win_{tag}/'; os.makedirs(O,exist_ok=True)
def gyro_dR(f):
    m=json.load(open(C+f'data/{f}/meta.json')); Rbc=np.array(m['T_body_cam'])[:3,:3]
    I=np.loadtxt(C+f'data/{f}/imu.csv',delimiter=','); t=I[:,0]*1e-9; w=I[:,1:4]; T=np.loadtxt(C+f'data/{f}/times.txt'); N=len(T); dR=np.tile(np.eye(3),(N,1,1))
    for i in range(1,N):
        mk=(t>T[i-1])&(t<=T[i]); dt=np.diff(np.concatenate([[T[i-1]],t[mk]])); Q=np.eye(3)
        for ww,d in zip(w[mk],dt):
            th=np.linalg.norm(ww)*d
            if th<1e-12: continue
            k=ww/np.linalg.norm(ww); K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); Q=Q@(np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K)
        dR[i]=Rbc.T@Q@Rbc
    return dR
class H1DPVO(DPVO):
    def set_flight(self,dR): self.dR=dR
    def __call__(self, tstamp, image, intrinsics):
        if (self.n+1)>=self.N: raise Exception('buffer')
        image=2*(image[None,None]/255.0)-0.5
        with torch.cuda.amp.autocast(enabled=self.cfg.MIXED_PRECISION):
            if heads:
                fmap,gmap,imap,patches,_,coords,_,_=self.network.patchify2(image,self.cfg.PATCHES_PER_FRAME,'infer',use_drop=drop>0)
                clr=torch.zeros(1,coords.shape[1],3,device='cuda')
            else:
                fmap,gmap,imap,patches,_,clr=self.network.patchify(image,patches_per_image=self.cfg.PATCHES_PER_FRAME,centroid_sel_strat=self.cfg.CENTROID_SEL_STRAT,return_color=True)
        self.tlist.append(tstamp); self.pg.tstamps_[self.n]=tstamp; self.pg.intrinsics_[self.n]=intrinsics/self.RES
        clr=(clr[0,:,[2,1,0]]+0.5)*(255.0/2); self.pg.colors_[self.n]=clr.to(torch.uint8)
        self.pg.index_[self.n+1]=self.n+1; self.pg.index_map_[self.n+1]=self.m+self.M
        if self.n>1:
            if gyro:
                last=int(self.pg.tstamps_[self.n-1]); Q=np.eye(3)
                for j in range(last+1,tstamp+1): Q=Q@self.dR[j]
                self.pg.poses_[self.n]=gyro_init(self.pg.poses_[self.n-1].float(),self.pg.poses_[self.n-2].float(),torch.tensor(Q).double().numpy(),0.5).to(self.pg.poses_.dtype)
            elif self.cfg.MOTION_MODEL=='DAMPED_LINEAR':
                P1=SE3(self.pg.poses_[self.n-1]); P2=SE3(self.pg.poses_[self.n-2]); *_,a,b,c=[1]*3+self.tlist; fac=(c-b)/(b-a)
                xi=self.cfg.MOTION_DAMPING*fac*(P1*P2.inv()).log(); self.pg.poses_[self.n]=(SE3.exp(xi)*P1).data
            else: self.pg.poses_[self.n]=self.poses[self.n-1]
        elif self.n==1 and gyro:
            last=int(self.pg.tstamps_[0]); Q=np.eye(3)
            for j in range(last+1,tstamp+1): Q=Q@self.dR[j]
            self.pg.poses_[1]=gyro_init(self.pg.poses_[0].float(),None,Q,0.0).to(self.pg.poses_.dtype)
        patches[:,:,2]=torch.rand_like(patches[:,:,2,0,0,None,None])
        if self.is_initialized:
            s=torch.median(self.pg.patches_[self.n-3:self.n,:,2]); patches[:,:,2]=s
        self.pg.patches_[self.n]=patches
        self.imap_[self.n%self.pmem]=imap.squeeze(); self.gmap_[self.n%self.pmem]=gmap.squeeze()
        self.fmap1_[:,self.n%self.mem]=F.avg_pool2d(fmap[0],1,1); self.fmap2_[:,self.n%self.mem]=F.avg_pool2d(fmap[0],4,4)
        self.counter+=1
        if self.n>0 and not self.is_initialized:
            if gyro:   # probe with the unrotated pose (stock behaviour) so rotation compensation does not delay init
                gp=self.pg.poses_[self.n].clone(); self.pg.poses_[self.n]=self.pg.poses_[self.n-1]; pr=self.motion_probe(); self.pg.poses_[self.n]=gp
            else: pr=self.motion_probe()
            if pr<2.0:
                self.pg.delta[self.counter-1]=(self.counter-2,SE3.Identity(1,device='cuda')[0]); return
        self.n+=1; self.m+=self.M
        self.append_factors(*self._DPVO__edges_forw()); self.append_factors(*self._DPVO__edges_back())
        if self.n==8 and not self.is_initialized:
            self.is_initialized=True
            for itr in range(12): self.update()
        elif self.is_initialized:
            self.update(); self.keyframe()
for f in flights:
    if os.path.exists(O+f+'.done'): continue
    torch.manual_seed(0); np.random.seed(0)
    m=json.load(open(C+f'data/{f}/meta.json')); cfg.merge_from_file(C+'ext/dpvo/config/default.yaml'); cfg.BUFFER_SIZE=1300
    T=np.loadtxt(C+f'data/{f}/times.txt'); intr=torch.tensor([m['fx'],m['fy'],m['cx'],m['cy']],dtype=torch.float).cuda()
    net=H1Net(heads=bool(heads)); 
    if ckpt=='stock': net.load_base(C+'ext/weights/dpvo.pth')
    else: net.load_state_dict(torch.load(ckpt,map_location='cpu'),strict=False)
    if drop>0: net.far_thr=drop
    if INT8:   # fake-quant: per-output-channel symmetric int8 on all weight tensors
        for n_,p_ in net.named_parameters():
            if p_.dim()>1:
                sc=p_.detach().abs().flatten(1).max(1).values.clamp(min=1e-8)/127; shp=[-1]+[1]*(p_.dim()-1); p_.data=(torch.round(p_.data/sc.view(shp)).clamp(-127,127)*sc.view(shp))
    slam=DPVO.__new__(H1DPVO); H1DPVO.__init__(slam,cfg,net,ht=480,wd=640,viz=False); slam.set_flight(gyro_dR(f) if gyro else None)
    W=24; out=np.full((len(T),W,8),np.nan,np.float32); init=np.zeros(len(T),np.int8); ms=np.zeros(len(T),np.float32)
    for i in range(len(T)):
        if STRIDE>1 and i%STRIDE:
            out[i]=out[i-1]; init[i]=init[i-1]; continue
        g=cv2.imread(C+f'data/{f}/images/{i:04d}.png',0); im=torch.from_numpy(np.repeat(g[None],3,0)).cuda()
        torch.cuda.synchronize(); t0=time.time()
        try: slam(i,im,intr)
        except Exception as ex: print('ERR',f,i,repr(ex)[:100]); break
        torch.cuda.synchronize(); ms[i]=(time.time()-t0)*1e3
        if slam.is_initialized and slam.n>0:
            init[i]=1; n=slam.n; k=min(W,n); out[i,:k,0]=slam.pg.tstamps_[n-k:n].cpu().numpy() if hasattr(slam.pg.tstamps_,'cpu') else np.array(slam.pg.tstamps_[n-k:n]); out[i,:k,1:]=slam.pg.poses_[n-k:n].cpu().numpy()
    np.save(O+f+'.npy',out); np.save(O+f+'.init.npy',init); np.save(O+f+'.ms.npy',ms); open(O+f+'.done','w').write('ok'); del slam,net; torch.cuda.empty_cache()
