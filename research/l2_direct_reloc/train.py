import sys,glob,numpy as np,torch,time,json,math,os
from common import *; from align import *
DMAX=float(os.environ.get('DMAX',1.0)); AMAX=float(os.environ.get('AMAX',45))
dev='cuda'; torch.manual_seed(0); np.random.seed(0)
MODE=sys.argv[1] if len(sys.argv)>1 else 'learned'; STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 6000; TAG=sys.argv[3] if len(sys.argv)>3 else MODE
W_,H_=(64,48) if MODE=='learned' else (80,60); KEY='I64' if MODE=='learned' else 'I80'
fl=sorted(glob.glob('prepd/*.npz')); fl=[f for f in fl if 'tmp' not in f]
nT=len(fl)-8; TRAIN=fl[:nT]; HOLD=fl[nT:]
def load(files):
    I=[];R=[];P=[];INV=[];CF=[]
    for f in files:
        d=np.load(f); I.append(d[KEY]); R.append(d['R']); P.append(d['p']); kf=d['kf']; off=np.concatenate([[0],np.cumsum(d['cnt'])]); pts=d['pts']
        inv=np.ones((100,H_,W_),np.float32); cf=np.zeros((100,H_,W_),np.float32)
        for i,k in enumerate(kf):
            q=pts[off[i]:off[i+1]]
            if len(q)>=6: inv[k//12],cf[k//12]=densify(q[:,0]*W_/80,q[:,1]*H_/60,q[:,2],H_,W_)
        INV.append(inv);CF.append(cf)
    return [torch.from_numpy(np.stack(x)) for x in (I,R,P,INV,CF)]
def mine(R,P,CF,fx,cx,cy,n_per=600,gapmin=100):
    """pairs (f,q,kslot) with dist<1, fwd angle<45, covisibility>0.4 via kf-depth reprojection check"""
    pairs=[]; F=R.shape[0]
    for f in range(F):
        Rc=R[f].numpy(); pc=P[f].numpy(); out=[]
        for q in range(0,1200,3):
            for s in range(100):
                k=s*12
                if abs(q-k)<gapmin or CF[f,s].sum()<20: continue
                d=np.linalg.norm(pc[q]-pc[k]); 
                if d>DMAX or d<0.03: continue
                if Rc[q][:,2]@Rc[k][:,2]<math.cos(math.radians(AMAX)): continue
                out.append((f,q,s))
        if len(out)>n_per: out=[out[i] for i in np.random.choice(len(out),n_per,replace=False)]
        pairs+=out
    return np.array(pairs)
def rel(R,P,f,q,k):  # T_q<-k (cam frames)
    Rq=R[f,q];Rk=R[f,k]; return Rq.transpose(-1,-2)@Rk, (Rq.transpose(-1,-2)@(P[f,k]-P[f,q])[...,None])[...,0]
def perturb(R,t,B):
    tm=torch.empty(B,device=dev).uniform_(0.03,0.30); td=torch.randn(B,3,device=dev); td=td/td.norm(dim=1,keepdim=True)
    ra=torch.empty(B,device=dev).uniform_(0.5,10)*math.pi/180; rd=torch.randn(B,3,device=dev); rd=rd/rd.norm(dim=1,keepdim=True)
    dR=so3exp(rd*ra[:,None]); return dR@R, t+td*tm[:,None]
def reproj_err(Rp,tp,Rg,tg,inv,cf,f,cx,cy,H,W):
    B=inv.shape[0]; vv,uu=torch.meshgrid(torch.arange(H,device=dev).float(),torch.arange(W,device=dev).float(),indexing='ij')
    z=1/inv.reshape(B,-1).clamp_min(1/30.); X=torch.stack([(uu.reshape(-1)[None]-cx)/f*z,(vv.reshape(-1)[None]-cy)/f*z,z],-1)
    def pr(R,t):
        Y=(R@X.transpose(1,2)).transpose(1,2)+t[:,None]; return torch.stack([f*Y[...,0]/Y[...,2].clamp_min(.05),f*Y[...,1]/Y[...,2].clamp_min(.05)],-1)
    e=(pr(Rp,tp)-pr(Rg,tg)).norm(dim=-1).clamp_max(15); w=(cf.reshape(B,-1)>0.7).float(); return (e*w).sum(1)/w.sum(1).clamp_min(1)
if __name__=='__main__':
    I,R,P,INV,CF=load(TRAIN); Ih,Rh,Ph,INVh,CFh=load(HOLD)
    fx,cx,cy=intr(W_,H_,np.load(fl[0])['fx0'],np.load(fl[0])['cx0'],np.load(fl[0])['cy0'])
    pairs=mine(R,P,CF,fx,cx,cy); pairsh=mine(Rh,Ph,CFh,fx,cx,cy,n_per=100); print('pairs',len(pairs),len(pairsh),flush=True)
    I,R,P,INV,CF=[x.to(dev) for x in (I,R,P,INV,CF)]; Ih,Rh,Ph,INVh,CFh=[x.to(dev) for x in (Ih,Rh,Ph,INVh,CFh)]
    enc=(Enc() if MODE=='learned' else Raw()).to(dev); opt=torch.optim.Adam(enc.parameters(),1e-3) if MODE=='learned' else None
    def batch(Is,Rs,Ps,INVs,CFs,pr,idx,train=True):
        f=torch.from_numpy(pr[idx,0]).to(dev); q=torch.from_numpy(pr[idx,1]).to(dev); s=torch.from_numpy(pr[idx,2]).to(dev); k=s*12
        Rg,tg=rel(Rs,Ps,f,q,k); Rg=Rg if Rg.dim()==3 else Rg
        Iq=Is[f,q][:,None].float(); Ik=Is[f,k][:,None].float(); inv=INVs[f,s][:,None]; cf=CFs[f,s][:,None]
        return Iq,Ik,inv,cf,Rg,tg
    # fix rel for advanced indexing
    def rel(Rs,Ps,f,q,k):
        Rq=Rs[f,q];Rk=Rs[f,k]; return Rq.transpose(-1,-2)@Rk,(Rq.transpose(-1,-2)@(Ps[f,k]-Ps[f,q])[...,None])[...,0]
    def run(Is,Rs,Ps,INVs,CFs,pr,idx,pert=True):
        Iq,Ik,inv,cf,Rg,tg=batch(Is,Rs,Ps,INVs,CFs,pr,idx); R0,t0=perturb(Rg,tg,len(idx))
        outs,info=align(enc(Ik),inv,cf,enc(Iq),fx,cx,cy,R0,t0)
        errs=[reproj_err(o[0],o[1],Rg,tg,inv[:,0],cf[:,0],fx,cx,cy,H_,W_) for o in outs]; e0=reproj_err(R0,t0,Rg,tg,inv[:,0],cf[:,0],fx,cx,cy,H_,W_)
        return outs,errs,e0,Rg,tg,R0,t0
    t0=time.time(); BS=48
    def evalhold():
        enc.eval(); out=[]
        with torch.no_grad():
            rs=np.random.RandomState(1); idx=rs.choice(len(pairsh),min(768,len(pairsh)),replace=False); E=[];TE=[];RE=[]
            for i in range(0,len(idx),128):
                outs,errs,e0,Rg,tg,_,_=run(Ih,Rh,Ph,INVh,CFh,pairsh,idx[i:i+128]); E.append(errs[-1].cpu())
                TE.append((outs[-1][1]-tg).norm(dim=1).cpu()); RE.append(torch.stack([torch.tensor(rotang((a.T@b).cpu().numpy())) for a,b in zip(outs[-1][0],Rg)]))
        E=torch.cat(E);TE=torch.cat(TE);RE=torch.cat(RE); enc.train()
        return dict(med_px=E.median().item(),succ_px=(E<1).float().mean().item(),med_t=TE.median().item(),succ=((TE<0.05)&(RE<1.5)).float().mean().item(),succ10=((TE<0.1)&(RE<3)).float().mean().item())
    if MODE=='learned':
        for st in range(STEPS):
            idx=np.random.randint(0,len(pairs),BS); outs,errs,e0,*_=run(I,R,P,INV,CF,pairs,idx)
            loss=sum(w*e.mean() for w,e in zip((0.3,0.5,1.0),errs)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(),1.0); opt.step()
            if st%250==0: print(st,'loss %.3f e0 %.2f eL %.3f'%(loss.item(),e0.mean().item(),errs[-1].mean().item()),evalhold() if st%1000==0 else '',flush=True)
        torch.save(enc.state_dict(),f'enc_{TAG}.pt')
    print('FINAL hold',TAG,json.dumps(evalhold()),flush=True)
    open(f'train_{TAG}.done','w').write('ok')
