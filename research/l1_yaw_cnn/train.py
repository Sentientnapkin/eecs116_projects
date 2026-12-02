"""python train.py NAME STEPS S_AUG [width list] ; env CUDA_VISIBLE_DEVICES. Saves ckpt/NAME.pt, res/NAME_eval.json (inner-val, val90, p0b)."""
import sys,time,json,math,os,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));from l1lib import *
name=sys.argv[1];steps=int(sys.argv[2]);S=float(sys.argv[3]);w=tuple(int(x) for x in sys.argv[4].split(',')) if len(sys.argv)>4 else (8,16,32,48,32)
KMIN=int(os.environ.get('KMIN',15));KMAX=int(os.environ.get('KMAX',30));KS=sorted({KMIN,(2*KMIN+KMAX)//3,(KMIN+2*KMAX)//3,KMAX});dev='cuda';torch.manual_seed(0);os.makedirs('ckpt',exist_ok=True)
D=load('train',dev);nm=D['names'];hold=set(sorted(nm,key=lambda s:hash(s.encode().hex()) if False else sum(map(ord,s))*7919%1009)[:40])
idx_tr=torch.tensor([i for i,n in enumerate(nm) if n not in hold],device=dev);idx_in=[i for i,n in enumerate(nm) if n in hold]
print('train flights',len(idx_tr),'hold',len(idx_in),flush=True)
net=Net(w).to(dev);print('macs',net.macs(),flush=True)
opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4);sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps,pct_start=0.05)
gen=torch.Generator(device=dev);gen.manual_seed(1)
def fwd(D,fi,t,k,S_,gen,train,nat_p=0.2):
    I0,I1,W,ok,E,Enat,u,kk=make_pairs(D,fi,t,k,S_,gen,nat_p);X=build_input(I1,W,ok,train,gen)
    return net(X,aux_of(D['fov'][fi],k.float(),u)),E,Enat,u
D2R=math.pi/180
def nll(o,E):
    s=o[:,3:].clamp(-9,5);err=(o[:,:3]-E/D2R/S*1.0*1.0)  # output units: aug-scale (S deg)
    return (0.5*(torch.exp(-s)*err**2+s)).mean(),err
@torch.no_grad()
def evaluate(D,sel,S_,nat_p,seed=123):
    net.eval();g=torch.Generator(device=dev);g.manual_seed(seed);R={}
    rows=[]
    for fi_ in sel:
        for k in KS:
            t=torch.arange(k+5,1200,12,device=dev);fi=torch.full_like(t,fi_);kk=torch.full_like(t,k)
            o,E,Enat,u=fwd(D,fi,t,kk,S_,g,False,nat_p)
            pe=o[:,:3]*S*D2R;yawp=(pe*u).sum(1);yawt=(E*u).sum(1);var=(torch.exp(o[:,3:].clamp(-9,5))*(S*D2R)**2*u**2).sum(1)
            rows.append(torch.stack([yawp,yawt,var,(E-pe).norm(dim=1),E.norm(dim=1),torch.full_like(yawp,fi_)],1).cpu())
    r=torch.cat(rows).numpy();out={}
    for sc in ('all','fo','ro','wa'):
        m=np.ones(len(r),bool) if sc=='all' else np.array([('-%s-'%sc) in D['names'][int(i)] for i in r[:,5]])
        if m.sum()==0:continue
        e=r[m,0]-r[m,1];b=r[m,1];z2=e**2/r[m,2]
        out[sc]=dict(n=int(m.sum()),yaw_rmse_deg=float(np.sqrt((e**2).mean())/D2R),bias_deg=float(e.mean()/D2R),gyro_only_rmse_deg=float(np.sqrt((b**2).mean())/D2R),
          rot3_rmse_deg=float(np.sqrt((r[m,3]**2).mean())/D2R),z2_mean=float(z2.mean()),cover1s=float((np.abs(e)<np.sqrt(r[m,2])).mean()),cover2s=float((np.abs(e)<2*np.sqrt(r[m,2])).mean()),sig_deg=float(np.sqrt(r[m,2].mean())/D2R))
    net.train();return out
t0=time.time();best=1e9
for it in range(1,steps+1):
    B=512;fi=idx_tr[torch.randint(len(idx_tr),(B,),device=dev,generator=gen)];k=torch.randint(KMIN,KMAX+1,(B,),device=dev,generator=gen)
    t=k+(torch.rand(B,device=dev,generator=gen)*(1200-k)).long().clamp(max=1199-k)
    o,E,Enat,u=fwd(D,fi,t,k,S,gen,True);loss,err=nll(o,E)
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();sched.step()
    if it%250==0:print(it,'loss %.4f yawerr(deg) %.3f t %.0fs'%(loss.item(),((err*u).sum(1)*S).pow(2).mean().sqrt().item() if False else (err.norm(dim=1).pow(2).mean().sqrt()*S).item(),time.time()-t0),flush=True)
    if it%2500==0 or it==steps:
        m=evaluate(D,idx_in,S,0.0);r=m['all']['yaw_rmse_deg'];print('INNER aug',json.dumps({k_:round(v,3) for k_,v in m['all'].items()}),flush=True)
        if r<best:best=r;torch.save(dict(sd=net.state_dict(),w=w,S=S,it=it),f'ckpt/{name}.pt')
ck=torch.load(f'ckpt/{name}.pt');net.load_state_dict(ck['sd']);res={'best_it':ck['it']}
res['inner_aug']=evaluate(D,idx_in,S,0.0);res['inner_nat']=evaluate(D,idx_in,0.0,1.0);del D;torch.cuda.empty_cache()
for sp in ('val90','p0b'):
    V=load(sp,dev);sel=list(range(len(V['names'])));res[sp+'_aug']=evaluate(V,sel,S,0.0);res[sp+'_nat']=evaluate(V,sel,0.0,1.0);del V
json.dump(res,open(f'res/{name}_eval.json','w'),indent=1);open(f'res/{name}.done','w').write('ok');print('DONE',flush=True)
