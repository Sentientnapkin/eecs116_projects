"""train.py --W 100|200 --nfl 384|1500 --seed 0 --tag NAME : body-frame ResMLP, MSE stage then hetero-NLL stage; val90 eval. writes res/NAME.json + res/NAME_val.npz + ckpt"""
import sys,glob,json,time,argparse,os,numpy as np,torch,torch.nn as nn; sys.path.insert(0,'.')
from common import *
ap=argparse.ArgumentParser(); ap.add_argument('--W',type=int,default=100); ap.add_argument('--nfl',type=int,default=384)
ap.add_argument('--seed',type=int,default=0); ap.add_argument('--mse_steps',type=int,default=12000); ap.add_argument('--nll_steps',type=int,default=8000)
ap.add_argument('--tag',default=None); ap.add_argument('--offset',type=int,default=0); ap.add_argument('--drop',type=float,default=0.1); ap.add_argument('--bs',type=int,default=4096); ap.add_argument('--width',type=int,default=384)
a=ap.parse_args(); tag=a.tag or f'A_W{a.W}_n{a.nfl}_s{a.seed}'; torch.manual_seed(a.seed); np.random.seed(a.seed)
dev='cuda'; W=a.W; K=50  # 0.25 s displacement horizon
R=json.load(open(D+'roster.json')); ids=[r['id'] for r in R['train1500']][a.offset:a.offset+a.nfl]   # first 384 == train384
att=torch.load(D+'data/att_train1500.pt')
class Set:
    def __init__(s,fs,att):
        d=load_set(fs,dev); s.ids=d['ids']; B,T=d['gyro'].shape[:2]; s.L=d['L'].to(dev)
        s.gyro=d['gyro'].float().to(dev); s.acc=d['acc'].float().to(dev); s.p=d['p'].to(dev); s.v=d['v'].to(dev)
        s.Rg=q2R(d['q'].float().to(dev)); s.t=d['t'].to(dev)
        qf=torch.zeros(B,T,4,device=dev); qf[...,0]=1
        for i,f in enumerate(s.ids): qf[i,:len(att[f])]=att[f].to(dev)
        s.upf=q2R(qf)[:,:,2,:]  # up vector in body (filter)
    def batch(s,b,e):
        """b flight idx, e end sample idx (tensors). returns x, y(6), meta"""
        ar=torch.arange(-W+1,1,device=dev); idx=e[:,None]+ar
        g=s.gyro[b[:,None],idx]/2.0; ac=s.acc[b[:,None],idx]/10.0
        up_e=s.upf[b,e]; up_s=s.upf[b,e-W+1]
        x=torch.cat([g.flatten(1),ac.flatten(1),up_e,up_s],1)
        Re=s.Rg[b,e]; vb=torch.einsum('nji,nj->ni',Re,s.v[b,e].float())
        Rs=s.Rg[b,e-K]; db=torch.einsum('nji,nj->ni',Rs,(s.p[b,e]-s.p[b,e-K]).float())
        return x,torch.cat([vb,db*4.0],1),up_e   # disp scaled x4 (=m per 0.25s -> ~m/s units)
class Net(nn.Module):
    def __init__(s,din,w,nb=4):
        super().__init__(); s.i=nn.Linear(din,w)
        s.bl=nn.ModuleList([nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Dropout(a.drop),nn.Linear(w,w)) for _ in range(nb)])
        s.o=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,12))
    def forward(s,x):
        h=s.i(x)
        for b in s.bl: h=h+b(h)
        o=s.o(h); return o[:,:6],o[:,6:].clamp(-8,4)
tr=Set([D+f'data/train1500/{i}.npz' for i in ids],{k:v for k,v in att.items()})
lo=max(W,K+1); 
def sample(S,n):
    b=torch.randint(0,len(S.ids),(n,),device=dev); e=lo+(torch.rand(n,device=dev)*(S.L[b]-lo-1)).long(); return b,e
din=W*6+6; net=Net(din,a.width).to(dev); print(tag,'params',sum(p.numel() for p in net.parameters()),'flights',len(ids),flush=True)
def run(steps,nll,lr):
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps,pct_start=0.1)
    for it in range(steps):
        b,e=sample(tr,a.bs); x,y,_=tr.batch(b,e)
        # aug: small random accel/gyro bias is implicit in data; add input noise
        m,lv=net(x)
        if nll:
            w=torch.exp(lv).detach()**0.5  # beta-NLL beta=0.5
            loss=(w*(0.5*lv+0.5*(y-m)**2*torch.exp(-lv))).mean()
        else: loss=((y-m)**2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),2.0); opt.step(); sch.step()
        if it%2000==0: print(tag,'nll' if nll else 'mse',it,loss.item(),flush=True)
t0=time.time(); run(a.mse_steps,False,2e-3); run(a.nll_steps,True,5e-4); print('train s',time.time()-t0)
os.makedirs(D+'res',exist_ok=True); torch.save(net.state_dict(),D+f'res/{tag}.pt')
# ---- val90 eval
vfs=sorted(glob.glob(D+'data/val90/*.npz')); va=Set(vfs,torch.load(D+'data/att_val90.pt')); net.eval()
rows=[]; 
with torch.no_grad():
    for i,fid in enumerate(va.ids):
        L=int(va.L[i]); e=torch.arange(lo,L,20,device=dev); b=torch.full_like(e,i); x,y,up=va.batch(b,e); m,lv=net(x)
        err=m-y; ev=err[:,:3]; 
        eh=ev-(ev*up).sum(1,keepdim=True)*up   # horizontal (gravity-perpendicular) velocity error
        yh=y[:,:3]-(y[:,:3]*up).sum(1,keepdim=True)*up
        rows.append(dict(id=fid,env=fid.split('-')[1],eh2=(eh**2).sum(1).cpu().numpy(),ehn=eh.norm(dim=1).cpu().numpy(),zero2=(yh**2).sum(1).cpu().numpy(),
                         ev3=ev.norm(dim=1).cpu().numpy(),ed=(err[:,3:]/4).norm(dim=1).cpu().numpy(),z2=((err**2)*torch.exp(-lv)).mean(1).cpu().numpy()))
res=dict(tag=tag,W=W,nfl=a.nfl,seed=a.seed,train_s=time.time()-t0)
def agg(sel,name):
    r=[x for x in rows if sel(x)]; c=lambda k:np.concatenate([x[k] for x in r])
    res[name]=dict(n=len(r),rmse_h=float(np.sqrt(c('eh2').mean())),mean_h=float(c('ehn').mean()),zero_rmse_h=float(np.sqrt(c('zero2').mean())),
                   mean3d=float(c('ev3').mean()),disp25_mean_m=float(c('ed').mean()),calib_z2=float(c('z2').mean()))
agg(lambda x:True,'all')
for e,n in (('ro','R'),('fo','F'),('wa','Wh')): agg(lambda x,e=e:x['env']==e,n)
print(json.dumps(res)); json.dump(res,open(D+f'res/{tag}.json','w'),indent=1)
# ---- anchor-aligned predictions on val90 shards for correlation with filter output (production incl. A2)
sd='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/post_a2_shards_v3/val90/'
out={}
with torch.no_grad():
    for i,fid in enumerate(va.ids):
        s=np.load(sd+fid+'.npz'); t0f=float(va.t[i,0]); en=np.round((s['endpoint_ns']*1e-9-t0f)/0.005).astype(int); an=np.round((s['anchor_ns']*1e-9-t0f)/0.005).astype(int)
        ok=(en>=lo)&(en<int(va.L[i])); e=torch.tensor(en[ok],device=dev); b=torch.full_like(e,i); x,y,up=va.batch(b,e); m,lv=net(x)
        out[fid]=dict(ok=ok,pred=m.cpu().numpy(),gt=y.cpu().numpy(),lv=lv.cpu().numpy(),span=(en-an)[ok])
np.save(D+f'res/{tag}_anchor.npy',out,allow_pickle=True)
