import glob,os,math,json,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
C='/data/backups/rganapa/Sebastian/tmp/l1cache/'
def load(split,dev,names=None):
    fs=sorted(glob.glob(C+split+'/*.npz'))
    if names is not None: fs=[f for f in fs if os.path.basename(f)[:-4] in names]
    G,Rg,Rw,fx,fov,nm=[],[],[],[],[],[]
    for f in fs:
        d=np.load(f);
        if len(d['G'])!=1200: continue
        G.append(d['G']);Rg.append(d['Rg']);Rw.append(d['Rwc']);fx.append(float(d['fx']));fov.append(float(d['fov']));nm.append(os.path.basename(f)[:-4])
    T=lambda a,dt:torch.from_numpy(np.stack(a)).to(dev,dt)
    return dict(G=T(G,torch.uint8),Rg=T(Rg,torch.float32),Rw=T(Rw,torch.float32),fx=torch.tensor(fx,device=dev),fov=torch.tensor(fov,device=dev),names=nm)
def skew(v):
    z=torch.zeros_like(v[...,0]);return torch.stack([z,-v[...,2],v[...,1],v[...,2],z,-v[...,0],-v[...,1],v[...,0],z],-1).reshape(v.shape[:-1]+(3,3))
def expm(v):
    th=v.norm(dim=-1,keepdim=True).clamp_min(1e-9)[...,None];K=skew(v/th[...,0])
    I=torch.eye(3,device=v.device,dtype=v.dtype);return I+torch.sin(th)*K+(1-torch.cos(th))*(K@K)
def logm(R):
    sk=0.5*torch.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1);s=sk.norm(dim=-1,keepdim=True)
    a=torch.atan2(s,((R[...,0,0]+R[...,1,1]+R[...,2,2]-1)/2)[...,None]);return sk*torch.where(s>1e-9,a/s.clamp_min(1e-9),torch.ones_like(s))
def warp(Isrc,R,fx):  # Isrc [B,1,48,64] float; R[B,3,3] maps cam_t rays -> cam_{t-k} rays; returns warped to t grid and valid mask
    B=Isrc.shape[0];dev=Isrc.device;cx,cy=31.5,23.5
    v,u=torch.meshgrid(torch.arange(48,device=dev,dtype=torch.float32),torch.arange(64,device=dev,dtype=torch.float32),indexing='ij')
    f=fx[:,None,None]
    r=torch.stack([(u[None]-cx)/f,(v[None]-cy)/f,torch.ones(B,48,64,device=dev)],-1)  # B,48,64,3
    rp=torch.einsum('bij,bhwj->bhwi',R,r);z=rp[...,2].clamp_min(1e-3)
    us=f*rp[...,0]/z+cx;vs=f*rp[...,1]/z+cy;ok=(rp[...,2]>1e-3)&(us>=-0.5)&(us<=63.5)&(vs>=-0.5)&(vs<=47.5)
    grid=torch.stack([(us+0.5)/64*2-1,(vs+0.5)/48*2-1],-1)
    W=F.grid_sample(Isrc,grid,mode='bilinear',padding_mode='border',align_corners=False)
    return W,ok[:,None].float()
def make_pairs(D,fi,t,k,S,gen,nat_p=0.2,tilt=0.4,yawmode='u'):
    """returns net input X[B,3,48,64], aux[B,5], label E rotvec (rad) cam-t frame, u (gravity-up axis in cam t), E_nat."""
    dev=D['G'].device;B=len(fi);tk=t-k
    Rgr=D['Rg'][fi,tk].transpose(1,2)@D['Rg'][fi,t];Rtr=D['Rw'][fi,tk].transpose(1,2)@D['Rw'][fi,t]
    up=torch.tensor([0,0,1.],device=dev);u=torch.einsum('bji,j->bi',D['Rw'][fi,t],up)  # R^T z
    psi=(torch.rand(B,device=dev,generator=gen)*2-1)*S*math.pi/180;psi=psi*(torch.rand(B,device=dev,generator=gen)>nat_p)
    dl=psi[:,None]*u+torch.randn(B,3,device=dev,generator=gen)*tilt*math.pi/180*(psi!=0)[:,None]
    Ru=Rgr@expm(dl);E=logm(Ru.transpose(1,2)@Rtr);Enat=logm(Rgr.transpose(1,2)@Rtr)
    I0=D['G'][fi,tk][:,None].float()/255;I1=D['G'][fi,t][:,None].float()/255
    W,ok=warp(I0,Ru,D['fx'][fi]);
    return I0,I1,W,ok,E,Enat,u,k
def build_input(I1,W,ok,train,gen=None):
    if train:
        B=I1.shape[0];g1=1+0.1*(torch.rand(B,1,1,1,device=I1.device,generator=gen)*2-1);g0=1+0.1*(torch.rand(B,1,1,1,device=I1.device,generator=gen)*2-1)
        I1=I1*g1;W=W*g0
    m=I1.mean((2,3),keepdim=True);Wn=(W-m)*ok;In=I1-m
    return torch.cat([In,Wn,(In-Wn)*ok],1)*4
class DW(nn.Module):
    def __init__(s,i,o,st):
        super().__init__();s.dw=nn.Conv2d(i,i,3,st,1,groups=i,bias=False);s.b1=nn.BatchNorm2d(i);s.pw=nn.Conv2d(i,o,1,bias=False);s.b2=nn.BatchNorm2d(o)
    def forward(s,x):return F.relu(s.b2(s.pw(F.relu(s.b1(s.dw(x))))))
class Net(nn.Module):
    def __init__(s,w=(8,16,32,48,32)):
        super().__init__();s.stem=nn.Sequential(nn.Conv2d(3,w[0],3,2,1,bias=False),nn.BatchNorm2d(w[0]),nn.ReLU())
        s.blocks=nn.Sequential(DW(w[0],w[1],2),DW(w[1],w[2],2),DW(w[2],w[3],1),DW(w[3],w[4],1))
        s.head=nn.Linear(w[4]*48+5,6);s.w=w
    def forward(s,x,aux):
        f=s.blocks(s.stem(x)).flatten(1);return s.head(torch.cat([f,aux],1))
    def macs(s):
        w=s.w;m=24*32*w[0]*27;h,ww=24,32;prev=w[0]
        for st,o in ((2,w[1]),(2,w[2]),(1,w[3]),(1,w[4])):
            h//=st;ww//=st;m+=h*ww*(prev*9+prev*o);prev=o
        return m+(w[4]*48+5)*6
def aux_of(fov,k,u):return torch.cat([(fov[:,None]-100)/25,(k[:,None]-22.5)/7.5,u],1)
