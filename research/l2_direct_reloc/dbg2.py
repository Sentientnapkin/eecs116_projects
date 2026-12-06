import sys; sys.argv=['x','raw']
src=open('train.py').read().split("if __name__=='__main__':")[0]; exec(src)
files=fl[:6]; Is,Rs,Ps,INVs,CFs=[x.to(dev) for x in load(files)]
fx,cx,cy=intr(W_,H_,148,0,0) if False else intr(W_,H_,375.6941777563998,319.5,239.5)
pr=mine(Rs.cpu(),Ps.cpu(),CFs.cpu(),fx,cx,cy,n_per=60)
def rel(Rs,Ps,f,q,k):
    Rq=Rs[f,q];Rk=Rs[f,k]; return Rq.transpose(-1,-2)@Rk,(Rq.transpose(-1,-2)@(Ps[f,k]-Ps[f,q])[...,None])[...,0]
idx=np.arange(0,len(pr),max(1,len(pr)//64))[:64]
f=torch.from_numpy(pr[idx,0]).to(dev);q=torch.from_numpy(pr[idx,1]).to(dev);s=torch.from_numpy(pr[idx,2]).to(dev);k=s*12
Rg,tg=rel(Rs,Ps,f,q,k); Iq=Is[f,q][:,None].float();Ik=Is[f,k][:,None].float();inv=INVs[f,s][:,None];cf=CFs[f,s][:,None]
enc=Raw()
for mag in (0.0,0.02,0.1,0.25):
    R0,t0=Rg,tg
    if mag>0:
        d=torch.randn(len(idx),3,device=dev);d=d/d.norm(dim=1,keepdim=True);t0=tg+d*mag; 
    for it in (0,3,8):
        outs,info=align(enc(Ik),inv,cf,enc(Iq),fx,cx,cy,R0,t0,iters=(it,it,it)) if it>0 else ([(R0,t0)],None)
        e=reproj_err(outs[-1][0],outs[-1][1],Rg,tg,inv[:,0],cf[:,0],fx,cx,cy,H_,W_)
        print(mag,it,'med px err %.3f terr %.3f'%(e.median().item(),(outs[-1][1]-tg).norm(dim=1).median().item()))
print('--- near pairs')
pr2=[]
for f_ in range(6):
    for s_ in range(5,95,3): pr2.append((f_,s_*12+12,s_))
pr2=np.array(pr2); idx=np.arange(len(pr2))[:64]
f=torch.from_numpy(pr2[idx,0]).to(dev);q=torch.from_numpy(pr2[idx,1]).to(dev);s=torch.from_numpy(pr2[idx,2]).to(dev);k=s*12
Rg,tg=rel(Rs,Ps,f,q,k); Iq=Is[f,q][:,None].float();Ik=Is[f,k][:,None].float();inv=INVs[f,s][:,None];cf=CFs[f,s][:,None]
print('dist med',tg.norm(dim=1).median().item(), 'conf mean',cf.mean().item())
for mag in (0.0,0.05):
    t0=tg+ (torch.randn(len(idx),3,device=dev).sign()*mag/1.7)
    for it in (0,3,8):
        outs,info=align(enc(Ik),inv,cf,enc(Iq),fx,cx,cy,Rg,t0,iters=(it,it,it)) if it>0 else ([(Rg,t0)],None)
        e=reproj_err(outs[-1][0],outs[-1][1],Rg,tg,inv[:,0],cf[:,0],fx,cx,cy,H_,W_)
        print(mag,it,'med px err %.3f terr %.3f'%(e.median().item(),(outs[-1][1]-tg).norm(dim=1).median().item()))
# check depth quality: reproject kf points with GT to query and compare intensities
print('--- self test q=k')
B=32; Ik=Is[0,np.arange(100)[:B]*12][:,None].float(); inv=INVs[0,:B][:,None]; cf=CFs[0,:B][:,None]+0.0+1.0
Rg=torch.eye(3,device=dev).expand(B,3,3).contiguous(); tg=torch.zeros(B,3,device=dev)
for mag in (0.02,0.1):
    t0=tg+torch.randn(B,3,device=dev).sign()*mag/1.7
    for it in (3,8):
        outs,info=align(enc(Ik),inv,cf,enc(Ik),fx,cx,cy,Rg,t0,iters=(it,it,it))
        print(mag,it,'terr %.4f'%(outs[-1][1]-tg).norm(dim=1).median().item(), info['cost'].median().item())
print('--- cost scan')
f=torch.from_numpy(pr2[idx,0]).to(dev);q=torch.from_numpy(pr2[idx,1]).to(dev);s=torch.from_numpy(pr2[idx,2]).to(dev);k=s*12
Rg,tg=rel(Rs,Ps,f,q,k); Iq=Is[f,q][:,None].float();Ik=Is[f,k][:,None].float();inv=INVs[f,s][:,None];cf=CFs[f,s][:,None]
Fk=enc(Ik);Fq=enc(Iq);B=len(idx)
vv,uu=torch.meshgrid(torch.arange(H_,device=dev).float(),torch.arange(W_,device=dev).float(),indexing='ij')
z=1/inv.reshape(B,-1).clamp_min(1/30.); X=torch.stack([(uu.reshape(-1)[None]-cx)/fx*z,(vv.reshape(-1)[None]-cy)/fx*z,z],-1)
m=(cf.reshape(B,-1)>0.9)
for name,dt in (('gt',torch.zeros(3)),('x.05',torch.tensor([.05,0,0.])),('x.1',torch.tensor([.1,0,0.])),('z.1',torch.tensor([0,0,.1])),('x.2',torch.tensor([.2,0,0.]))):
    t0=tg+dt.to(dev); Y=(Rg@X.transpose(1,2)).transpose(1,2)+t0[:,None]
    uv=torch.stack([fx*Y[...,0]/Y[...,2]+cx,fx*Y[...,1]/Y[...,2]+cy],-1)
    ok=m&(uv[...,0]>1)&(uv[...,0]<W_-2)&(uv[...,1]>1)&(uv[...,1]<H_-2)&(Y[...,2]>0.1)
    r=(sample(Fq,uv)-Fk.reshape(B,1,-1).transpose(1,2)).abs().squeeze(-1)
    print(name,'mean |r| %.4f  nvalid %.1f'%((r*ok).sum()/ok.sum(),ok.sum(1).float().mean().item()))
print('--- axes')
for lam,iters in ((1e-2,(6,5,4)),(1.0,(6,5,4)),(1e-2,(3,0,0)),(1e-2,(0,0,3)),(1e-2,(0,3,0))):
    outs,info=align(Fk,inv,cf,Fq,fx,cx,cy,Rg,tg+0.05,iters=iters,lam=lam) if sum(iters)>0 else None
    d=(outs[-1][1]-tg); print(lam,iters,'axis mean abs',d.abs().mean(0).tolist(),'rot deg',np.median([rotang((a.T@b).cpu().numpy()) for a,b in zip(outs[-1][0],Rg)]))
