import os,sys,glob,numpy as np,torch,torch.nn.functional as F,math,time
from net import G
PD=float(os.environ.get('POSD','1.0'));PA=float(os.environ.get('POSA','45'));ND=float(os.environ.get('NEGD','1.5'));NC=float(os.environ.get('NEGC','0.3'));D=int(sys.argv[1]); TAG=sys.argv[2]; STEPS=int(sys.argv[3]); dev='cuda'
fl=[]
for f in sorted(glob.glob('../l2_direct_reloc/prepd/*.npz')):
    d=np.load(f); fl.append((d['I64'],d['p'],d['R'][:,:,2]))
va=set(range(0,len(fl),10)); tr=[i for i in range(len(fl)) if i not in va]
net=G(D).to(dev); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=STEPS)
rng=np.random.RandomState(0)
def aug(x):
    B=x.shape[0]; x=x*(0.7+0.6*torch.rand(B,1,1,1,device=dev))+30*(torch.rand(B,1,1,1,device=dev)-.5)
    th=(torch.rand(B,device=dev)-.5)*0.1; tx=(torch.rand(B,device=dev)-.5)*0.1; ty=(torch.rand(B,device=dev)-.5)*0.1
    A=torch.stack([torch.stack([torch.cos(th),-torch.sin(th),tx],1),torch.stack([torch.sin(th),torch.cos(th),ty],1)],1)
    return F.grid_sample(x,F.affine_grid(A,x.shape,align_corners=False),padding_mode='border',align_corners=False)+torch.randn_like(x)*3
def batch(fi,n=8):
    I,p,f=fl[fi]; N=len(p); out=[]
    for _ in range(n):
        for _t in range(20):
            i=rng.randint(N); d=np.linalg.norm(p-p[i],axis=1); c=(f@f[i]); ok=np.where((d<PD)&(c>math.cos(math.radians(PA)))&(abs(np.arange(N)-i)>=(80 if rng.rand()<.7 else 8)))[0]
            if len(ok): out.append((i,rng.choice(ok))); break
    return out
def val():
    net.eval(); r=[]
    with torch.no_grad():
        for fi in va:
            I,p,f=fl[fi]; e=net(torch.from_numpy(I[::6]).float()[:,None].to(dev)).cpu().numpy(); pp=p[::6];ff=f[::6];N=len(pp);hit=0;tot=0
            S=e@e.T
            for q in range(40,N):
                tr_=[j for j in range(q-33) if np.linalg.norm(pp[q]-pp[j])<1 and ff[q]@ff[j]>.707]
                if not tr_: continue
                top=np.argsort(-S[q,:q-33])[:4]; tot+=1; hit+=any(j in tr_ for j in top)
            r.append((hit,tot))
    net.train(); h=sum(a for a,b in r); t=sum(b for a,b in r); return h/max(t,1)
t0=time.time()
for s in range(STEPS):
    A=[];P=[];FI=[]
    for fi in rng.choice(tr,32):
        for i,j in batch(fi): A.append(fl[fi][0][i]);P.append(fl[fi][0][j]);FI.append((fi,fl[fi][1][i],fl[fi][2][i]))
    if len(A)<32: continue
    xa=torch.from_numpy(np.array(A)).float()[:,None].to(dev); xp=torch.from_numpy(np.array(P)).float()[:,None].to(dev)
    ea=net(aug(xa)); ep=net(aug(xp)); S=ea@ep.T/0.07
    fid=np.array([a for a,_,_ in FI]); pos=np.array([b for _,b,_ in FI]); fw=np.array([c for _,_,c in FI])
    same=fid[:,None]==fid[None]; dd=np.linalg.norm(pos[:,None]-pos[None],axis=-1); cc=fw@fw.T
    neg=same&((dd>ND)|(cc<NC)); eye=np.eye(len(A),dtype=bool)
    # positive-equivalent (same flight, close & aligned) other entries are masked out
    mask=torch.from_numpy(neg|eye).to(dev); S=S.masked_fill(~mask,-1e4)
    lab=torch.arange(len(A),device=dev); loss=(F.cross_entropy(S,lab)+F.cross_entropy(S.T,lab))/2
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s%500==0 or s==STEPS-1: print(s,float(loss),'val_r@4' if s%2500==0 else '',val() if s%2500==0 or s==STEPS-1 else '',time.time()-t0,flush=True)
torch.save(net.state_dict(),f'g_{TAG}.pt'); open(f'train_{TAG}.done','w').write('ok')
