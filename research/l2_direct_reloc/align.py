import torch, torch.nn as nn, torch.nn.functional as Fn, math
def skew(v):
    z=torch.zeros_like(v[...,0]); return torch.stack([z,-v[...,2],v[...,1],v[...,2],z,-v[...,0],-v[...,1],v[...,0],z],-1).reshape(*v.shape[:-1],3,3)
def so3exp(w):
    th=w.norm(dim=-1,keepdim=True).clamp_min(1e-9)[...,None]; K=skew(w/th[...,0]); I=torch.eye(3,device=w.device,dtype=w.dtype).expand_as(K)
    return I+torch.sin(th)*K+(1-torch.cos(th))*(K@K)
class Enc(nn.Module):
    """3-layer feature encoder on a 64x48 gray image: conv3x3 1->4, dw conv3x3 (4), conv1x1 4->4. MACs/px = 36+36+16."""
    def __init__(s,C=4):
        super().__init__(); s.c1=nn.Conv2d(1,C,3,padding=1); s.dw=nn.Conv2d(C,C,3,padding=1,groups=C); s.pw=nn.Conv2d(C,C,1)
    def forward(s,img):  # img (B,1,H,W) float 0..255
        m=img.mean((2,3),keepdim=True); sd=img.std((2,3),keepdim=True)+1.0; x=(img-m)/sd
        return s.pw(Fn.relu(s.dw(Fn.relu(s.c1(x)))))
class Raw(nn.Module):
    def forward(s,img):
        m=img.mean((2,3),keepdim=True); sd=img.std((2,3),keepdim=True)+1.0; return (img-m)/sd
def grad(F):
    gx=torch.zeros_like(F); gy=torch.zeros_like(F)
    gx[...,1:-1]=(F[...,2:]-F[...,:-2])*0.5; gy[...,1:-1,:]=(F[...,2:,:]-F[...,:-2,:])*0.5; return gx,gy
def sample(M,uv):  # M (B,C,H,W), uv (B,N,2) pixel coords (centre convention) -> (B,N,C)
    H,W=M.shape[-2:]; g=torch.stack([(uv[...,0]+0.5)/W*2-1,(uv[...,1]+0.5)/H*2-1],-1)[:,:,None,:]
    return Fn.grid_sample(M,g,mode='bilinear',padding_mode='border',align_corners=False)[...,0].transpose(1,2)
def pyr(x,L): 
    out=[x]
    for _ in range(L-1): out.append(Fn.avg_pool2d(out[-1],2))
    return out[::-1]   # coarse->fine
def K_level(fx,cx,cy,s): return fx/s,(cx+0.5)/s-0.5,(cy+0.5)/s-0.5
def align(Fk,Ik,Ck,Fq,fx,cx,cy,R0,t0,iters=(6,5,4),lam=1e-2,scale=1.0,sub=1):
    """LM direct alignment, coarse->fine. Fk,Fq (B,C,H,W) finest-level features; Ik inv-depth (B,1,H,W); Ck conf (B,1,H,W).
    R0,t0 = init T_q<-k. Returns per-level (R,t) list and info dict (cost, nv, Hess, cover) at the final state."""
    L=len(iters); pk=pyr(Fk,L); pq=pyr(Fq,L); pi=pyr(Ik,L); pc=pyr(Ck,L); R,t=R0,t0; outs=[]; B=R0.shape[0]
    for l in range(L):
        s=2**(L-1-l); f,cu,cv=K_level(fx,cx,cy,s); F0=pk[l]; Fq_l=pq[l]; _,C,H,W=F0.shape
        gx,gy=grad(Fq_l); inv=pi[l].clamp_min(1/30.); cf=pc[l]
        vv,uu=torch.meshgrid(torch.arange(H,device=F0.device,dtype=F0.dtype),torch.arange(W,device=F0.device,dtype=F0.dtype),indexing='ij')
        sel=((uu+vv)%sub==0).reshape(-1) if (sub>1 and l==L-1) else torch.ones(H*W,dtype=torch.bool,device=F0.device)
        u=uu.reshape(-1)[sel]; v=vv.reshape(-1)[sel]; z=(1/inv.reshape(B,-1)[:,sel])
        X=torch.stack([(u[None]-cu)/f*z,(v[None]-cv)/f*z,z],-1)
        Fk_s=F0.reshape(B,C,-1)[:,:,sel].transpose(1,2); w0=cf.reshape(B,-1)[:,sel]
        rho_max=math.log(1+4.0)
        def ev(R,t,jac=True):
            Xq=(R@X.transpose(1,2)).transpose(1,2)+t[:,None]; zq=Xq[...,2].clamp_min(0.05)
            uv=torch.stack([f*Xq[...,0]/zq+cu,f*Xq[...,1]/zq+cv],-1)
            vm=((Xq[...,2]>0.1)&(uv[...,0]>1)&(uv[...,0]<W-2)&(uv[...,1]>1)&(uv[...,1]<H-2)).to(F0.dtype)
            r=sample(Fq_l,uv)-Fk_s; q=(r**2).sum(-1)/(scale**2*C)
            cost=(w0*(vm*torch.log1p(q)+(1-vm)*rho_max)).sum(1)
            if not jac: return cost,None,None,vm,r
            gxs=sample(gx,uv); gys=sample(gy,uv); ir=1/zq
            a=torch.stack([f*ir,torch.zeros_like(ir),-f*Xq[...,0]*ir*ir],-1); b=torch.stack([torch.zeros_like(ir),f*ir,-f*Xq[...,1]*ir*ir],-1)
            Jp=gxs[...,None]*a[:,:,None,:]+gys[...,None]*b[:,:,None,:]
            J=torch.cat([Jp,torch.cross(Xq[:,:,None,:].expand_as(Jp),Jp,dim=-1)],-1)
            w=w0*vm/(1+q); Jw=J*w[...,None,None]
            return cost,torch.einsum('bnck,bncj->bkj',Jw,J),torch.einsum('bnck,bnc->bk',Jw,r),vm,r
        lm=torch.full((B,),lam,device=F0.device,dtype=F0.dtype)
        cost,Hs,g,vm,r=ev(R,t)
        if l==0: cost00=cost/w0.sum(1).clamp_min(1e-6)
        for it in range(iters[l]):
            Hd=Hs+lm[:,None,None]*torch.diag_embed(torch.diagonal(Hs,dim1=1,dim2=2).clamp_min(1e-6))+1e-6*torch.eye(6,device=Hs.device,dtype=Hs.dtype)
            d=-torch.linalg.solve(Hd,g[...,None])[...,0]; dR=so3exp(d[:,3:]); Rn=dR@R; tn=(dR@t[...,None])[...,0]+d[:,:3]
            cn,Hn,gn,vmn,rn=ev(Rn,tn); ok=(cn<cost)
            o3=ok[:,None,None]
            R=torch.where(o3,Rn,R); t=torch.where(ok[:,None],tn,t); Hs=torch.where(o3,Hn,Hs); g=torch.where(ok[:,None],gn,g); cost=torch.where(ok,cn,cost); vm=torch.where(ok[:,None],vmn,vm); r=torch.where(ok[:,None,None],rn,r)
            lm=torch.where(ok,lm/3,lm*4).clamp(1e-4,1e4)
        outs.append((R,t))
    q=(r**2).sum(-1)/(scale**2*C); wv=w0*vm
    return outs,dict(cost0=cost00,cost=(wv*torch.log1p(q)).sum(1)/wv.sum(1).clamp_min(1e-6),nv=wv.sum(1),Hess=Hs,cover=wv.sum(1)/w0.sum(1).clamp_min(1e-6),rms=((wv*q).sum(1)/wv.sum(1).clamp_min(1e-6)).sqrt())
