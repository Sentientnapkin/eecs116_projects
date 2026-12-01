"""d4 end-to-end VIO (no MSCKF): derotated 3-frame CNN + IMU encoder + gated fusion + GRU -> body-frame velocity; gyro-integrated attitude.
python e2e.py --name n250 --flights 250 --iters 8000 [--res 64]; seeds fixed. GPU via CUDA_VISIBLE_DEVICES."""
import argparse,json,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
ap=argparse.ArgumentParser(); ap.add_argument('--name',required=True); ap.add_argument('--flights',type=int,default=250)
ap.add_argument('--iters',type=int,default=8000); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--T',type=int,default=80)
ap.add_argument('--evalonly',action='store_true'); ap.add_argument('--bs',type=int,default=16); ap.add_argument('--w',type=int,default=48); ap.add_argument('--hid',type=int,default=256); ap.add_argument('--lr',type=float,default=1e-3)
a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); dev='cuda'
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/d4_e2e/'; DT=0.25; H,W=48,64
def load(p,nfl=None):
    z=np.load(p); fl=z['fl']; keep=np.ones(len(fl),bool) if nfl is None else fl<nfl
    S_names=z['names']
    d={k:z[k][keep] for k in 'fr R f g vb V Tbc K ph fl'.split()}
    t={k:torch.from_numpy(v) for k,v in d.items()}
    for k in 'R f g vb V Tbc K'.split(): t[k]=t[k].float().to(dev)
    t['fr']=t['fr'].to(dev); t['names']=z['names']; names=z['names'][d['fl']]; ph=d['ph']
    if 'val' in p: G=np.load(D+'val_gt.npz'); get=lambda n,q:G[f'{n}_p{q}']
    else: get=lambda n,q:np.load(D+'gt/'+n+'.npz')[f'T{q}']
    Tg=np.stack([get(str(n),int(q)) for n,q in zip(names,ph)]); t['Rg']=torch.from_numpy(Tg[:,:,:3,:3]).float().to(dev); t['pg']=torch.from_numpy(Tg[:,:,:3,3]).float().to(dev); return t
def rotvec(Rm):  # (...,3,3)->(...,3)
    c=((Rm[...,0,0]+Rm[...,1,1]+Rm[...,2,2]-1)/2).clamp(-1,1); th=torch.acos(c)
    v=torch.stack([Rm[...,2,1]-Rm[...,1,2],Rm[...,0,2]-Rm[...,2,0],Rm[...,1,0]-Rm[...,0,1]],-1)
    s=torch.sin(th).clamp(min=1e-6)[...,None]; return torch.where(th[...,None]<1e-4,v/2,v/(2*s)*th[...,None])
u0,v0=torch.meshgrid(torch.arange(W,device=dev).float(),torch.arange(H,device=dev).float(),indexing='xy')
def warp(fr_src,Rrel,K,Rbc):
    """fr_src (N,H,W) float; Rrel (N,3,3)=R_ref^T R_src (body). returns src image resampled into ref view + mask"""
    N=len(fr_src); Rc=Rbc.T@Rrel@Rbc
    fx,fy,cx,cy=[K[:,i].view(N,1,1) for i in range(4)]
    ds=torch.stack([(u0-cx)/fx,(v0-cy)/fy,torch.ones(N,H,W,device=dev)],-1)
    dk=torch.einsum('nji,nhwj->nhwi',Rc,ds); z=dk[...,2].clamp(min=1e-3)
    gx=((fx*dk[...,0]/z+cx)+.5)/W*2-1; gy=((fy*dk[...,1]/z+cy)+.5)/H*2-1
    o=F.grid_sample(fr_src[:,None],torch.stack([gx,gy],-1),mode='bilinear',padding_mode='zeros',align_corners=False)[:,0]
    return o,((gx.abs()<=1)&(gy.abs()<=1)&(dk[...,2]>1e-3)).float()
def norm(x,m):
    mean=(x*m).sum((1,2),keepdim=True)/m.sum((1,2),keepdim=True).clamp(min=1); var=(((x-mean)*m)**2).sum((1,2),keepdim=True)/m.sum((1,2),keepdim=True).clamp(min=1)
    return (x-mean)/(var.sqrt()+5.)*m
def batch(S,si,k0,T,train):
    """sequences si (B,), start k0 (B,), length T (+2 frames of history, clamped). returns img (B,T,C,H,W), imu (B,T,18), Rc (B,T,3,3), vb (B,T,3)"""
    B=len(si); ks=k0[:,None]+torch.arange(T,device=dev)[None]  # (B,T)
    gi=lambda off:(ks-off).clamp(min=0)
    ar=si[:,None].expand(B,T)
    fr=lambda off:S['fr'][ar,gi(off)].float()
    R=lambda off:S['R'][ar,gi(off)]
    N=B*T; Rk=R(0); Rbc=S['Tbc'][si[0],:3,:3]
    Kk=S['K'][si][:,None].expand(B,T,4).reshape(N,4)
    I0=fr(0).reshape(N,H,W); ims=[I0]; ms=[torch.ones_like(I0)]; ws=[]
    for off in (1,2):
        Rrel=(Rk.transpose(-1,-2)@R(off)).reshape(N,3,3); o,m=warp(fr(off).reshape(N,H,W),Rrel,Kk,Rbc); ims.append(o); ms.append(m)
    n=[norm(x,m) for x,m in zip(ims,ms)]
    cx=torch.linspace(-1,1,W,device=dev).view(1,1,W).expand(N,H,W); cy=torch.linspace(-1,1,H,device=dev).view(1,H,1).expand(N,H,W)
    x=torch.stack([n[0],n[1],n[2],n[0]-n[1],n[1]-n[2],ms[1],ms[2],cx,cy],1)
    if train: x[:,:5]+=0.03*torch.randn_like(x[:,:5])
    f=lambda off:S['f'][ar,gi(off)]; g=lambda off:S['g'][ar,gi(off)]
    dv=lambda off:torch.einsum('btji,btj->bti',R(off),S['V'][ar,gi(off)]-S['V'][ar,(gi(off)-1).clamp(min=0)])/(DT*9.81)
    rv=lambda off:rotvec(R(off+1).transpose(-1,-2)@R(off))
    imu=torch.cat([f(0)/9.81,f(1)/9.81,g(0),g(1),dv(0),dv(1),rv(0),rv(1),(S['K'][si,0]/50)[:,None,None].expand(B,T,1)],-1)
    return x.view(B,T,9,H,W),imu,Rk,S['vb'][ar,ks],rv(0),S['Rg'][ar,ks],S['pg'][ar,ks]
class DS(nn.Module):
    def __init__(s,i,o,st): super().__init__(); s.d=nn.Conv2d(i,i,3,st,1,groups=i); s.p=nn.Conv2d(i,o,1); s.n=nn.GroupNorm(8,o); s.sk=nn.Conv2d(i,o,1,st) if (i!=o or st>1) else nn.Identity()
    def forward(s,x): return F.gelu(s.n(s.p(s.d(x))))+s.sk(x)
class Net(nn.Module):
    def __init__(s,hid=256):
        super().__init__()
        s.cnn=nn.Sequential(nn.Conv2d(9,32,3,2,1),nn.GroupNorm(8,32),nn.GELU(),DS(32,64,1),DS(64,64,2),DS(64,128,1),DS(128,128,2),DS(128,192,1),DS(192,192,2),nn.AdaptiveAvgPool2d((3,4)),nn.Flatten(),nn.Linear(192*12,hid),nn.GELU())
        s.imu=nn.Sequential(nn.Linear(25,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,hid))
        s.gate=nn.Sequential(nn.Linear(2*hid,hid),nn.GELU(),nn.Linear(hid,hid))
        s.gru=nn.GRU(hid,hid,2,batch_first=True); s.head=nn.Sequential(nn.Linear(hid+hid,128),nn.GELU(),nn.Linear(128,6))
    def forward(s,x,imu,h=None):
        B,T=x.shape[:2]; zv=s.cnn(x.flatten(0,1)).view(B,T,-1); zi=s.imu(imu)
        z=zv*torch.sigmoid(s.gate(torch.cat([zv,zi],-1)))+zi
        y,h=s.gru(z,h); o=s.head(torch.cat([y,z],-1)); return torch.cat([o[...,:3]*2.0,o[...,3:]*0.03],-1),h
def expm(w):
    th=w.norm(dim=-1,keepdim=True).clamp(min=1e-8)[...,None]; k=w/th[...,0]; K=torch.zeros(*w.shape[:-1],3,3,device=w.device)
    K[...,0,1]=-k[...,2];K[...,0,2]=k[...,1];K[...,1,0]=k[...,2];K[...,1,2]=-k[...,0];K[...,2,0]=-k[...,1];K[...,2,1]=k[...,0]
    return torch.eye(3,device=w.device)+torch.sin(th)*K+(1-torch.cos(th))*(K@K)
def attitude(R0,rv,db):  # R0 (B,3,3) initial world<-body; per-step rv (B,T,3) (rv[:,0] ignored), db (B,T,3) -> (B,T,3,3)
    dR=expm(rv-db*DT); Rs=[R0]
    for t in range(1,rv.shape[1]): Rs.append(Rs[-1]@dR[:,t])
    return torch.stack(Rs,1)
def integ_w(v,Rh):  # world positions rel start
    w=torch.einsum('btij,btj->bti',Rh,v); P=torch.cumsum(0.5*DT*(w[:,1:]+w[:,:-1]),1); return torch.cat([torch.zeros_like(P[:,:1]),P],1)
def integ(v,Rk):  # body vel (B,T,3), R (B,T,3,3) -> P (B,T,3) trapezoid in gyro/world frame, P[0]=0
    w=torch.einsum('btij,btj->bti',Rk,v); P=torch.cumsum(0.5*DT*(w[:,1:]+w[:,:-1]),1); return torch.cat([torch.zeros_like(P[:,:1]),P],1)
hub=lambda e,d=1.0:F.huber_loss(e,torch.zeros_like(e),delta=d)
if __name__=='__main__':
    net=Net(a.hid).to(dev)
    if not a.evalonly: S=load(D+'train1000.npz',a.flights); ns=len(S['ph']); print(a.name,'train seqs',ns,flush=True)
    print('params',sum(p.numel() for p in net.parameters())/1e6,'M',flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(opt,a.lr,total_steps=a.iters,pct_start=0.05)
    T=a.T; hs=[h for h in (4,20,40,80) if h<T]; t0=time.time()
    for it in range(0 if a.evalonly else a.iters):
        net.train(); si=torch.randint(0,ns,(a.bs,),device=dev); k0=torch.randint(0,240-T+1,(a.bs,),device=dev)
        x,imu,Rk,vb,rv,Rg,pg=batch(S,si,k0,T,True)
        with torch.autocast('cuda',dtype=torch.bfloat16): o,_=net(x,imu)
        o=o.float(); v=o[...,:3]; Rh=attitude(Rg[:,0],rv,o[...,3:]); P=integ_w(v,Rh); Pg=pg-pg[:,:1]
        loss=hub(v-vb)
        for h in hs: loss=loss+hub(((P[:,h:]-P[:,:-h])-(Pg[:,h:]-Pg[:,:-h]))/np.sqrt(h*DT))*1.0
        for h in hs[1:]: loss=loss+3*hub(rotvec(Rh[:,h:].transpose(-1,-2)@Rg[:,h:])/np.sqrt(h*DT))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sch.step()
        if it%250==0: print(it,float(loss),f'{time.time()-t0:.0f}s',flush=True)
    if a.evalonly: net.load_state_dict(torch.load(D+a.name+'.pt'))
    else: torch.save(net.state_dict(),D+a.name+'.pt')
    # eval open-loop on val90 (full 240-step sequences, phases 0 and 2)
    V=load(D+'val90.npz'); G=np.load(D+'val_gt.npz'); net.eval(); res=[]; ms=json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/val90_manifest.json'))['val']
    out=[]; floor=[]
    with torch.no_grad():
        for s in range(len(V['ph'])):
            nm=str(V['names'][int(V['fl'][s])]); p=int(V['ph'][s]); si=torch.tensor([s],device=dev)
            x,imu,Rk,vb,rv,Rg,pg=batch(V,si,torch.zeros(1,dtype=torch.long,device=dev),240,False)
            with torch.autocast('cuda',dtype=torch.bfloat16): o,_=net(x,imu)
            o=o.float(); v=o[...,:3]; Rh=attitude(Rg[:,0],rv,o[...,3:]); Pn=integ_w(v,Rh)[0]+pg[0,0]
            Rh0=attitude(Rg[:,0],rv,torch.zeros_like(rv)); Pf=integ_w(vb,Rh0)[0]+pg[0,0]  # floor: GT velocity, gyro-only attitude
            PgR=integ_w(v,Rg)[0]+pg[0,0]  # oracle: GT attitude
            ate=lambda P:float(((P-pg[0])**2).sum(1).mean().sqrt())
            out.append(dict(id=nm,phase=p,ate=ate(Pn),floor=ate(Pf),ate_gtR=ate(PgR),setting_class=str(G[nm+'_env']),vrmse=float((v-vb).norm(dim=-1).mean()),rot_deg=float(torch.rad2deg(rotvec(Rh[0,-1].T@Rg[0,-1]).norm()))))
    json.dump(out,open(D+a.name+'_val90_all.json','w'))
    ph0=[r for r in out if r['phase']==0]; json.dump([{k:r[k] for k in('id','ate','setting_class')} for r in ph0],open(f'/data/backups/rganapa/Sebastian/gen3/evals/d4_{a.name}__val90.json','w'))
    for ph,rs in ((0,ph0),(2,[r for r in out if r['phase']==2])):
        m={e:np.mean([r['ate'] for r in rs if r['setting_class']==e]) for e in('room','warehouse','forest')}
        print('phase',ph,'ATE plain',np.mean([r['ate'] for r in rs]),'weighted',.5*m['room']+.25*m['warehouse']+.25*m['forest'],m,'ATE with GT attitude (velocity-only error)',np.mean([r['ate_gtR'] for r in rs]),'gyro-attitude floor',np.mean([r['floor'] for r in rs]),'vrmse',np.mean([r['vrmse'] for r in rs]),'final rot err deg',np.mean([r['rot_deg'] for r in rs]))
