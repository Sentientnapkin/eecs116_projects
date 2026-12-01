"""Probe C: differentiable ESKF (oracle attitude, IMU propagation, stochastic-clone velocity+0.25s displacement updates from the Probe-A head)."""
import torch
from netlib import *
G=torch.tensor([0.,0.,-9.81],device=dev)
def rot_cov(R,lv,scale):  # R diag(exp(lv)) R^T * scale
    d=torch.exp(lv)*scale; return torch.einsum('...ij,...j,...kj->...ik',R,d,R)
def eskf(S,b,s0,nupd,net,rs=1.0,sub=5,train=False,ret_cov=False):
    """S Set, b (B,) flight idx, s0 (B,) start sample (>=W,K). nupd updates of 0.25 s. returns est pos (B,nupd+1,3), gt pos (B,nupd+1,3), plus dead-reckoning pos."""
    B=len(b); dt=0.005*sub; ns=K//sub
    ek=s0[:,None]+K*torch.arange(1,nupd+1,device=dev)[None]           # update end samples (B,nupd)
    bu=b[:,None].expand(B,nupd)
    m,lv=net(S.x(bu,ek)) if net is not None else (None,None)
    p=S.p[b,s0].float(); v=S.v[b,s0].clone(); ba=torch.zeros(B,3,device=dev); pc=p.clone()
    x=torch.cat([p,v,ba,pc],1); P=torch.zeros(B,12,12,device=dev)
    P[:,0:3,0:3]=torch.eye(3,device=dev)*1e-4; P[:,3:6,3:6]=torch.eye(3,device=dev)*1e-3; P[:,6:9,6:9]=torch.eye(3,device=dev)*0.1**2; P[:,9:12,9:12]=P[:,0:3,0:3]
    qv=0.28**2/200; qba=1e-6
    Fb=torch.eye(12,device=dev).expand(B,12,12).clone(); Tclone=torch.eye(12,device=dev); Tclone[9:12,:]=0; Tclone[9:12,0:3]=torch.eye(3,device=dev)
    ests=[x[:,0:3]]; gts=[S.p[b,s0].float()]; dr=[]; I3=torch.eye(3,device=dev)
    for k in range(nupd):
        for j in range(ns):
            i0=s0+k*K+j*sub; mid=i0+sub//2
            idx=(i0+1)[:,None]+torch.arange(sub,device=dev)[None]; f=S.acc[b[:,None],idx].mean(1)
            R=S.Rg[b,mid]; a=torch.einsum('bij,bj->bi',R,f-x[:,6:9])+G
            x=torch.cat([x[:,0:3]+x[:,3:6]*dt+0.5*a*dt*dt,x[:,3:6]+a*dt,x[:,6:12]],1)
            Fb=Fb.clone(); Fb[:,0:3,3:6]=I3*dt; Fb[:,3:6,6:9]=-R*dt
            P=Fb@P@Fb.transpose(1,2); P=P.clone(); P[:,3:6,3:6]=P[:,3:6,3:6]+I3*qv*dt; P[:,6:9,6:9]=P[:,6:9,6:9]+I3*qba*dt
        if m is not None:
            e=ek[:,k]; Re=S.Rg[b,e]; Rs=S.Rg[b,e-K]
            for kind in (0,1):
                H=torch.zeros(B,3,12,device=dev)
                if kind==0:
                    z=torch.einsum('bij,bj->bi',Re,m[:,k,0:3]); H[:,:,3:6]=I3; Rm=rot_cov(Re,lv[:,k,0:3],rs); pred=x[:,3:6]
                else:
                    z=torch.einsum('bij,bj->bi',Rs,m[:,k,3:6]/4); H[:,:,0:3]=I3; H[:,:,9:12]=-I3; Rm=rot_cov(Rs,lv[:,k,3:6],rs)/16; pred=x[:,0:3]-x[:,9:12]
                Sm=H@P@H.transpose(1,2)+Rm; Kg=torch.linalg.solve(Sm,H@P).transpose(1,2)   # P H^T S^-1 (P symmetric)
                x=x+torch.einsum('bij,bj->bi',Kg,z-pred); IKH=torch.eye(12,device=dev)-Kg@H
                P=IKH@P@IKH.transpose(1,2)+Kg@Rm@Kg.transpose(1,2); P=0.5*(P+P.transpose(1,2))
        # clone reset
        x=x@Tclone.T+torch.cat([torch.zeros(B,9,device=dev),torch.zeros(B,3,device=dev)],1); P=Tclone@P@Tclone.T
        ests.append(x[:,0:3]); gts.append(S.p[b,s0+(k+1)*K].float())
    return torch.stack(ests,1),torch.stack(gts,1)
