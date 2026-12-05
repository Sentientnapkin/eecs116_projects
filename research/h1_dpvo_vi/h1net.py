"""h1net.py : DPVO + gyro rotation init + DINO-VO-style heads (patch saliency, inverse-depth prior).  Env: c0_venv + c0_ceiling/ext/env.sh, PYTHONPATH=c0_ceiling/ext/dpvo"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from dpvo.net import VONet, CorrBlock, DIM, autocast
from dpvo import altcorr, projective_ops as pops
from dpvo.lietorch import SE3
from dpvo.utils import *
from dpvo.ba import BA

def mat2quat(R):
    """3x3 numpy rotation -> xyzw"""
    t=np.trace(R)
    if t>0:
        s=np.sqrt(t+1)*2; q=[(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s,0.25*s]
    elif R[0,0]>R[1,1] and R[0,0]>R[2,2]:
        s=np.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; q=[0.25*s,(R[0,1]+R[1,0])/s,(R[0,2]+R[2,0])/s,(R[2,1]-R[1,2])/s]
    elif R[1,1]>R[2,2]:
        s=np.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; q=[(R[0,1]+R[1,0])/s,0.25*s,(R[1,2]+R[2,1])/s,(R[0,2]-R[2,0])/s]
    else:
        s=np.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; q=[(R[0,2]+R[2,0])/s,(R[1,2]+R[2,1])/s,0.25*s,(R[1,0]-R[0,1])/s]
    q=np.array(q); return q/np.linalg.norm(q)

def gyro_init(d1, d2, dR, damp=0.5):
    """new w2c pose (data [7]: t,q xyzw) from previous poses d1 (n-1), d2 (n-2 or None), camera-frame gyro rotation dR (cam n-1 -> n, c2w composition: Rc_n=Rc_{n-1} dR).
    Rotation from gyro; camera centre by damped linear extrapolation (d2) or held."""
    M1=SE3(d1.view(1,1,7)).matrix()[0,0].double().cpu().numpy(); R1=M1[:3,:3]; t1=M1[:3,3]; C1=-R1.T@t1
    Rn=dR.T@R1
    if d2 is not None:
        M2=SE3(d2.view(1,1,7)).matrix()[0,0].double().cpu().numpy(); C2=-M2[:3,:3].T@M2[:3,3]; Cn=C1+damp*(C1-C2)
    else: Cn=C1
    tn=-Rn@Cn
    return torch.tensor(np.concatenate([tn,mat2quat(Rn)]),dtype=d1.dtype,device=d1.device)

class H1Net(VONet):
    def __init__(self, heads=True):
        super().__init__()
        self.heads=heads
        if heads:
            self.head=nn.Sequential(nn.Conv2d(DIM,96,1),nn.ReLU(inplace=True),nn.Conv2d(96,96,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(96,2,1))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.far_thr=0.05   # drop patches whose predicted disparity (1/m) < far_thr   (>20 m)
    def load_base(self, path):
        sd=torch.load(path,map_location='cpu'); sd={k.replace('module.',''):v for k,v in sd.items() if 'update.lmbda' not in k}
        print('load',self.load_state_dict(sd,strict=False))
    def head_maps(self, imap):
        hm=self.head(imap); return hm[:,0], hm[:,1]     # saliency logit, log disparity (1/m)
    def select(self, sal, ld, M, mode, mix=0.5, use_drop=True):
        """sal,ld [n,h,w] -> coords [n,M,2] float (x,y).  mode random|train|infer"""
        n,h,w=sal.shape; dev=sal.device
        def rnd(k):
            return torch.stack([torch.randint(1,w-1,(n,k),device=dev),torch.randint(1,h-1,(n,k),device=dev)],-1).float()
        if mode=='random' or not self.heads: return rnd(M)
        s=sal.detach().float().clone(); ld=ld.float(); s[:,0]=-1e9; s[:,-1]=-1e9; s[:,:,0]=-1e9; s[:,:,-1]=-1e9
        if use_drop: s=s.masked_fill(ld.detach()<np.log(self.far_thr),-1e9)
        if mode=='train':
            k=int(M*mix); g=-torch.log(-torch.log(torch.rand_like(s).clamp(1e-9,1-1e-9)))
            idx=(s+g).flatten(1).topk(k,dim=1).indices
            c=torch.stack([idx%w,idx//w],-1).float()
            return torch.cat([c,rnd(M-k)],1)
        # infer: 5x5 NMS then top-M
        mp=F.max_pool2d(s[:,None],5,1,2)[:,0]; s2=torch.where(s>=mp,s,torch.full_like(s,-1e9))
        idx=s2.flatten(1).topk(M,dim=1).indices
        return torch.stack([idx%w,idx//w],-1).float()
    def patchify2(self, images, M=80, mode='random', mix=0.5, use_drop=True):
        P=self.P; pf=self.patchify
        fmap=pf.fnet(images)/4.0; imap=pf.inet(images)/4.0
        b,n,c,h,w=fmap.shape
        sal=ld=None
        if self.heads: sal,ld=self.head_maps(imap[0])
        coords=self.select(sal if sal is not None else torch.zeros(n,h,w,device='cuda'), ld, M, mode, mix, use_drop)
        imapp=altcorr.patchify(imap[0],coords,0).view(b,-1,DIM,1,1)
        gmap=altcorr.patchify(fmap[0],coords,P//2).view(b,-1,128,P,P)
        disps=torch.ones(b,n,h,w,device='cuda'); grid,_=coords_grid_with_index(disps,device=fmap.device)
        patches=altcorr.patchify(grid[0],coords,P//2).view(b,-1,3,P,P)
        index=torch.arange(n,device='cuda').view(n,1).repeat(1,M).reshape(-1)
        return fmap,gmap,imapp,patches,index,coords,sal,ld

    @autocast(enabled=False)
    def forward_train(self, images, poses, intrinsics, dR=None, STEPS=14, mode='train', use_gyro=True, use_drop=False, aux=True):
        """poses: GT w2c SE3 [1,N]; dR [N,3,3] torch (cam i-1 -> i) or None"""
        images=2*(images/255.0)-0.5; intrinsics=intrinsics/4.0
        fmap,gmap,imap,patches,ix,coords0,sal,ld=self.patchify2(images,80,mode,use_drop=use_drop)
        corr_fn=CorrBlock(fmap,gmap); b,N,c,h,w=fmap.shape; p=self.P
        Ps=poses
        d=patches[...,2,p//2,p//2]; patches=set_depth(patches,torch.rand_like(d))
        kk,jj=flatmeshgrid(torch.where(ix<8)[0],torch.arange(0,8,device='cuda'),indexing='ij'); ii=ix[kk]
        imap=imap.view(b,-1,DIM); net=torch.zeros(b,len(kk),DIM,device='cuda',dtype=torch.float)
        Gs=SE3.IdentityLike(poses)
        if use_gyro and dR is not None:
            for n in range(1,N):
                Gs.data[0,n]=gyro_init(Gs.data[0,n-1],Gs.data[0,n-2] if n>=2 else None,dR[n],damp=0.0 if n<8 else 0.5)
        traj=[]; bounds=[-64,-64,w+64,h+64]; lastw=None
        while len(traj)<STEPS:
            Gs=Gs.detach(); patches=patches.detach(); n=ii.max()+1
            if len(traj)>=8 and n<images.shape[1]:
                if use_gyro and dR is not None: Gs.data[0,n]=gyro_init(Gs.data[0,n-1],Gs.data[0,n-2],dR[n],0.5)
                else: Gs.data[:,n]=Gs.data[:,n-1]
                kk1,jj1=flatmeshgrid(torch.where(ix<n)[0],torch.arange(n,n+1,device='cuda'),indexing='ij')
                kk2,jj2=flatmeshgrid(torch.where(ix==n)[0],torch.arange(0,n+1,device='cuda'),indexing='ij')
                ii=torch.cat([ix[kk1],ix[kk2],ii]); jj=torch.cat([jj1,jj2,jj]); kk=torch.cat([kk1,kk2,kk])
                net=torch.cat([torch.zeros(b,len(kk1)+len(kk2),DIM,device='cuda'),net],dim=1)
                if np.random.rand()<0.1:
                    k=(ii!=(n-4))&(jj!=(n-4)); ii=ii[k]; jj=jj[k]; kk=kk[k]; net=net[:,k]
                patches[:,ix==n,2]=torch.median(patches[:,(ix==n-1)|(ix==n-2),2]); n=ii.max()+1
            coords=pops.transform(Gs,patches,intrinsics,ii,jj,kk); coords1=coords.permute(0,1,4,2,3).contiguous()
            corr=corr_fn(kk,jj,coords1)
            net,(delta,weight,_)=self.update(net,imap[:,kk],corr,None,ii,jj,kk)
            target=coords[...,p//2,p//2,:]+delta
            for itr in range(2):
                Gs,patches=BA(Gs,patches,intrinsics,target,weight,1e-4,ii,jj,kk,bounds,ep=10,fixedp=1,structure_only=False)
            traj.append((Gs[:,:n],Ps[:,:n]))
        out=dict(traj=traj)
        if aux and self.heads:
            with torch.no_grad():   # pseudo labels: GT-pose structure-only BA (metric depth) + mean confidence weights
                G2=SE3(poses.data.clone()); p2=patches.detach().clone(); nt=net.detach()
                for it in range(6):
                    cc=pops.transform(G2,p2,intrinsics,ii,jj,kk); corr=corr_fn(kk,jj,cc.permute(0,1,4,2,3).contiguous())
                    nt,(dl,wt,_)=self.update(nt,imap[:,kk],corr,None,ii,jj,kk)
                    tg=cc[...,p//2,p//2,:]+dl
                    G2,p2=BA(G2,p2,intrinsics,tg,wt,1e-4,ii,jj,kk,bounds,ep=10,fixedp=0,structure_only=True)
                Mtot=patches.shape[1]
                cnt=torch.zeros(Mtot,device='cuda').index_add_(0,kk,torch.ones(len(kk),device='cuda'))
                ws=torch.zeros(Mtot,device='cuda').index_add_(0,kk,wt[0].mean(-1))/cnt.clamp(min=1)
                disp=p2[0,:,2,p//2,p//2]
            out.update(coords=coords0,sal=sal,ld=ld,lab_w=ws,lab_cnt=cnt,lab_disp=disp,M=80)
        return out

def pose_loss(traj):
    loss=0.; m={}
    for i,(P1,P2) in enumerate(traj):
        if i<2: continue
        N=P1.shape[1]; ii,jj=torch.meshgrid(torch.arange(N),torch.arange(N),indexing='ij'); ii=ii.reshape(-1).cuda(); jj=jj.reshape(-1).cuda(); k=ii!=jj; ii=ii[k]; jj=jj[k]
        P1=P1.inv(); P2=P2.inv(); t1=P1.matrix()[...,:3,3]; t2=P2.matrix()[...,:3,3]
        A,B=t2[0],t1[0]; EA=A.mean(0); EB=B.mean(0); VarA=((A-EA).norm(dim=1)**2).mean()
        H=((A-EA).T@(B-EB))/len(A); U,D,V=torch.linalg.svd(H); s=(VarA/D.sum().clamp(min=1e-6)).detach().clamp(max=10.0)
        P1=P1.scale(s.view(1,1)); dP=P1[:,ii].inv()*P1[:,jj]; dG=P2[:,ii].inv()*P2[:,jj]
        e1=(dP*dG.inv()).log(); tr=e1[...,0:3].norm(dim=-1); ro=e1[...,3:6].norm(dim=-1); loss=loss+10.0*(tr.mean()+ro.mean())
        m=dict(tr=tr.mean().item(),ro=ro.mean().item())
    return loss,m

def head_loss(o):
    sal,ld,c=o['sal'],o['ld'],o['coords']; n,M=c.shape[:2]
    x=c[...,0].long(); y=c[...,1].long(); fi=torch.arange(n,device='cuda').view(n,1).expand(n,M)
    s=sal[fi,y,x].reshape(-1); l=ld[fi,y,x].reshape(-1); w=o['lab_w']; cnt=o['lab_cnt']
    v=cnt>=2
    ls=F.binary_cross_entropy_with_logits(s[v],w[v].clamp(0,1)); 
    d=o['lab_disp']; vd=v&torch.isfinite(d)&(d>0)&(w>0.25); tgt=torch.log(d.clamp(0.01,20.0))
    ldl=F.smooth_l1_loss(l[vd],tgt[vd]) if vd.any() else l.sum()*0
    return ls,ldl,dict(sal=ls.item(),dep=float(ldl),nv=int(vd.sum()))
