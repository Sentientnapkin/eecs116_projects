"""d3 learned gain modulation on a differentiable ESKF fed with real snace_vsc K5 displacement stream. python gm.py --seed 0 --tag s0"""
import torch,torch.nn as nn,numpy as np,json,time,argparse,math,collections
ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--tag',default='s0'); ap.add_argument('--it0',type=int,default=400); ap.add_argument('--it1',type=int,default=1500)
ap.add_argument('--bs',type=int,default=64); ap.add_argument('--const_ctl',type=int,default=1); a=ap.parse_args()
dev='cuda'; torch.manual_seed(a.seed); np.random.seed(a.seed); T=0.25; ENV={'ro':0,'fo':1,'wa':2}
def load(n):
    D=torch.load(f'data/{n}.pt'); ids=sorted(D); N=239
    S={k:torch.stack([D[i][k] for i in ids]).to(dev) for k in ('d','R','dv','dp','Rbar','gp','gf')}; S['env']=torch.tensor([ENV[D[i]['env']] for i in ids],device=dev); S['ids']=ids; return S
tr,va=load('train'),load('val')
mu=tr['gf'].mean((0,1)); sd=tr['gf'].std((0,1)).clamp(min=1e-3)
for S in (tr,va): S['fn']=((S['gf']-mu)/sd).clamp(-5,5)
NF=tr['fn'].shape[-1]
class Gain(nn.Module):
    def __init__(s,h=96):
        super().__init__(); s.h=h; s.pre=nn.Sequential(nn.Linear(3+1+3+NF,128),nn.GELU(),nn.Linear(128,h)); s.cell=nn.GRUCell(h,h); s.o=nn.Sequential(nn.Linear(h,64),nn.GELU(),nn.Linear(64,1)); nn.init.zeros_(s.o[2].weight); nn.init.constant_(s.o[2].bias,-0.22)  # m=1 at init
    def forward(s,x,hs): hs=s.cell(s.pre(x),hs); return 0.2+1.8*torch.sigmoid(s.o(hs)[:,0]),hs
class Filt(nn.Module):
    def __init__(s):
        super().__init__()
        s.lr=nn.Parameter(torch.log(torch.tensor([0.05,0.05,0.05]))); s.lqv=nn.Parameter(torch.tensor(math.log(0.3))); s.lqp=nn.Parameter(torch.tensor(math.log(0.02))); s.lv0=nn.Parameter(torch.tensor(math.log(0.2))); s.lba=nn.Parameter(torch.tensor(math.log(0.1)))
        s.gain=Gain()
    def run(s,S,b,s0,n,use_gain,const=None):
        B=len(b); I3=torch.eye(3,device=dev); idx=lambda k:(b,s0+k)
        d0=S['d'][b,s0-1]/T; x=torch.zeros(B,12,device=dev); x[:,3:6]=d0
        P=torch.zeros(B,12,12,device=dev); P[:,0:3,0:3]=I3*1e-4; P[:,3:6,3:6]=I3*torch.exp(2*s.lv0); P[:,6:9,6:9]=I3*torch.exp(2*s.lba); P[:,9:12,9:12]=P[:,0:3,0:3]
        Tc=torch.eye(12,device=dev); Tc[9:12,:]=0; Tc[9:12,0:3]=I3
        hs=torch.zeros(B,s.gain.h,device=dev); ests=[x[:,0:3]]; ms=[]; ph=torch.zeros(B,3,device=dev)
        r2=torch.exp(2*s.lr); qv=torch.exp(2*s.lqv)*T; qp=torch.exp(2*s.lqp)*T
        for k in range(n):
            ii=idx(k+0); Rb=S['Rbar'][ii]; Rs=S['R'][ii]
            ba=x[:,6:9]; bc=torch.einsum('bij,bj->bi',Rb,ba)
            p=x[:,0:3]+x[:,3:6]*T+S['dp'][ii]-0.5*T*T*bc; v=x[:,3:6]+S['dv'][ii]-T*bc
            x=torch.cat([p,v,x[:,6:12]],1)
            F=torch.eye(12,device=dev).expand(B,12,12).clone(); F[:,0:3,3:6]=I3*T; F[:,0:3,6:9]=-0.5*T*T*Rb; F[:,3:6,6:9]=-T*Rb
            P=F@P@F.transpose(1,2); Q=torch.zeros(12,12,device=dev); Q[3:6,3:6]=I3*qv**2*0+I3*torch.exp(2*s.lqv)*T; Q[0:3,0:3]=I3*torch.exp(2*s.lqp)*T; P=P+Q
            H=torch.zeros(B,3,12,device=dev); H[:,:,0:3]=I3; H[:,:,9:12]=-I3
            Rm0=torch.einsum('bij,j,bkj->bik',Rs,r2,Rs)
            z=S['d'][ii]; y=z-(x[:,0:3]-x[:,9:12]); Sm0=H@P@H.transpose(1,2)+Rm0
            if use_gain:
                nis=(y[:,None,:]@torch.linalg.solve(Sm0,y[:,:,None]))[:,0,0]
                yb=torch.einsum('bji,bj->bi',Rs,y)/0.1; phb=torch.einsum('bji,bj->bi',Rs,ph)/0.1
                inp=torch.cat([yb.clamp(-10,10),torch.log1p(nis)[:,None],phb.clamp(-10,10),S['fn'][ii]],1)
                m,hs=s.gain(inp,hs)
            else: m=torch.ones(B,device=dev) if const is None else const.expand(B)
            ms.append(m)
            Rm=Rm0/m[:,None,None]; Sm=H@P@H.transpose(1,2)+Rm
            Kg=torch.linalg.solve(Sm,H@P).transpose(1,2); dx=torch.einsum('bij,bj->bi',Kg,y); x=x+dx; ph=dx[:,0:3]
            IKH=torch.eye(12,device=dev)-Kg@H; P=IKH@P@IKH.transpose(1,2)+Kg@Rm@Kg.transpose(1,2); P=0.5*(P+P.transpose(1,2))
            x=x@Tc.T; P=Tc@P@Tc.T; ests.append(x[:,0:3])
        return torch.stack(ests,1),torch.stack(ms,1)
def gt(S,b,s0,n): return S['gp'][b[:,None],s0[:,None]+torch.arange(n+1,device=dev)[None]]-S['gp'][b,s0][:,None]
def batch(S,n,B):
    b=torch.randint(0,len(S['ids']),(B,),device=dev); s0=1+(torch.rand(B,device=dev)*(239-n-1)).long(); return b,s0
def loss_fn(est,g): e=(est-g).norm(dim=-1); return torch.sqrt(e**2+1e-4).mean()
def chain(S,b,s0,n):
    c=torch.cumsum(torch.stack([S['d'][b,s0+k] for k in range(n)],1),1); return torch.cat([torch.zeros_like(c[:,:1]),c],1)
F=Filt().to(dev); t0=time.time(); log=lambda *x:print(*x,flush=True)
def train(params,iters,use_gain,tag):
    opt=torch.optim.Adam(params,lr=3e-3 if not use_gain else 2e-3); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,iters)
    for it in range(iters):
        n=40 if it%2==0 else 80; b,s0=batch(tr,n,a.bs); est,_=F.run(tr,b,s0,n,use_gain); l=loss_fn(est,gt(tr,b,s0,n))
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(params,2.0); opt.step(); sch.step()
        if it%100==0: log(tag,it,iters,round(l.item(),4),round(time.time()-t0))
@torch.no_grad()
def evaluate(S,use_gain,arm,const=None):
    out={}
    for hz,n in (('10s',40),('20s',80),('full',238)):
        rows=[];
        for st in range(1,239-n+1,n):
            for c in range(0,len(S['ids']),64):
                b=torch.arange(c,min(c+64,len(S['ids'])),device=dev); s0=torch.full_like(b,st)
                if arm=='chain': est=chain(S,b,s0,n); m=None
                else: est,m=F.run(S,b,s0,n,use_gain,const)
                e=(est-gt(S,b,s0,n)).norm(dim=-1); rows.append((S['env'][b],e.mean(1),e[:,-1],None if m is None else m.mean(1),None if m is None else m.std(1)))
        env=torch.cat([r[0] for r in rows]); em=torch.cat([r[1] for r in rows]); ee=torch.cat([r[2] for r in rows]); o={}
        for nm,k in (('R',0),('F',1),('W',2),('all',None)):
            mk=(env==k) if k is not None else torch.ones_like(env,dtype=torch.bool); o[nm]=dict(mean_err=float(em[mk].mean()),end_err=float(ee[mk].mean()),n=int(mk.sum()))
            if rows[0][3] is not None:
                mm=torch.cat([r[3] for r in rows]); ss=torch.cat([r[4] for r in rows]); o[nm].update(m_mean=float(mm[mk].mean()),m_std_within=float(ss[mk].mean()),m_std_across=float(mm[mk].std()))
        out[hz]=o
    return out
res={'args':vars(a)}
res['chain_prod']=evaluate(va,False,'chain')
train([p for n,p in F.named_parameters() if not n.startswith('gain')],a.it0,False,'base')
res['params_base']={n:float(p.exp().mean()) for n,p in F.named_parameters() if n.startswith('l')}
res['eskf_fixed']=evaluate(va,False,'eskf'); log('fixed',json.dumps({k:v['all'] for k,v in res['eskf_fixed'].items()})); log('chain',json.dumps({k:v['all'] for k,v in res['chain_prod'].items()}))
base_state={k:v.clone() for k,v in F.state_dict().items()}
# treatment: GRU + scalars jointly (scalars init at baseline optimum)
train(list(F.parameters()),a.it1,True,'gru')
res['eskf_gru']=evaluate(va,True,'eskf'); log('gru',json.dumps({k:v['all'] for k,v in res['eskf_gru'].items()}))
res['train_eval_gru']=None
# control: baseline continues training same extra iterations (scalars only) from baseline state, for equal-budget fairness
if a.const_ctl:
    F2=F; F.load_state_dict(base_state); train([p for n,p in F.named_parameters() if not n.startswith('gain')],a.it1,False,'ctl'); res['eskf_fixed_ctl']=evaluate(va,False,'eskf'); log('ctl',json.dumps({k:v['all'] for k,v in res['eskf_fixed_ctl'].items()}))
json.dump(res,open(f'res/{a.tag}.json','w'),indent=1); log('done',round(time.time()-t0))
