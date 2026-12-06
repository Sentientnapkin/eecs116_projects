"""Probe C: rollout-supervised vs standalone-NLL head inside a differentiable ESKF. python C.py [--rs_epochs 10]"""
import sys,json,time,argparse,os,copy; from eskf import *
ap=argparse.ArgumentParser(); ap.add_argument('--W',type=int,default=200); ap.add_argument('--ckpt',default='A_W200_n384_s0'); ap.add_argument('--epochs',type=int,default=10)
ap.add_argument('--wpf',type=int,default=3); ap.add_argument('--bs',type=int,default=48); ap.add_argument('--lr',type=float,default=3e-4); ap.add_argument('--nll_steps',type=int,default=2000)
ap.add_argument('--seed',type=int,default=0); ap.add_argument('--tag',default='C'); a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac/'; W=a.W
R=json.load(open(D+'roster.json')); ids=[r['id'] for r in R['train384']]
tr=Set([D+f'data/train1500/{i}.npz' for i in ids],torch.load(D+'data/att_train1500.pt'),W)
va=Set(sorted(glob.glob(D+'data/val90/*.npz')),torch.load(D+'data/att_val90.pt'),W)
def mk(): n=Net(W*6+6,384).to(dev); n.load_state_dict(torch.load(D+f'res/{a.ckpt}.pt')); return n
lo=max(W,K+1)+1
def rand_win(S,n,nupd):
    b=torch.randint(0,len(S.ids),(n,),device=dev); hi=S.L[b]-nupd*K-2; s0=lo+(torch.rand(n,device=dev)*(hi-lo)).long(); return b,s0
def pe(est,gt): return (est-gt).norm(dim=-1)   # (B,T) position error
def rollout_loss(net,nupd,rs=1.0):
    b,s0=rand_win(tr,a.bs,nupd); est,gt=eskf(tr,b,s0,nupd,net,rs); e=pe(est,gt); return (torch.sqrt(e**2+1e-4)).mean(),e
def nll_step_loss(net,bs=4096):
    b=torch.randint(0,len(tr.ids),(bs,),device=dev); e=lo+(torch.rand(bs,device=dev)*(tr.L[b]-lo-1)).long(); x=tr.x(b,e); y=tr.y(b,e); m,lv=net(x)
    w=torch.exp(lv).detach()**0.5; return (w*(0.5*lv+0.5*(y-m)**2*torch.exp(-lv))).mean()
@torch.no_grad()
def evaluate(S,net,rs,nup,starts=(2.0,),stride_s=None):
    if net is not None: net.eval()
    T=nup*K; bs_,ss_,names=[],[],[]
    for i,fid in enumerate(S.ids):
        L=int(S.L[i])
        for s in range(max(400,lo),L-T-2,T): bs_.append(i); ss_.append(s); names.append(fid.split('-')[1])
    out=[]
    for c in range(0,len(bs_),256):
        b=torch.tensor(bs_[c:c+256],device=dev); s0=torch.tensor(ss_[c:c+256],device=dev); est,gt=eskf(S,b,s0,nup,net,rs); E=pe(est,gt).cpu()
        out+= [(names[c+k],E[k:k+1]) for k in range(len(E))]
    return out
def summ(out,nup):
    r={}
    for env,n in (('ro','R'),('fo','F'),('wa','Wh'),(None,'all')):
        es=[e for en,e in out if env is None or en==env]; E=torch.cat(es); r[n]=dict(n=int(len(E)),end_err_mean=float(E[:,-1].mean()),end_err_med=float(E[:,-1].median()),traj_mean=float(E.mean()))
    return r
res={'args':vars(a)}
def eval_arm(name,net,rs=1.0):
    res[name]={}
    for T in (10,20):
        nup=T*4; res[name][f'{T}s']=summ(evaluate(va,net,rs,nup),nup)
    print(name,json.dumps({k:v['all'] for k,v in res[name].items()}),flush=True)
t0=time.time()
eval_arm('dead_reckon',None)
# global noise scale for standalone head chosen on TRAIN rollouts (10 s)
net0=mk(); best=None
with torch.no_grad():
    net0.eval()
    for rs in (1,2,4,8,16,32):
        torch.manual_seed(1); l=np.mean([rollout_loss(net0,40,rs)[0].item() for _ in range(6)]); print('train rs',rs,l)
        if best is None or l<best[0]: best=(l,rs)
rs0=best[1]; res['rs_standalone']=rs0
eval_arm('A_head_standalone_rs1',net0,1.0); eval_arm(f'A_head_standalone_rs{rs0}',net0,float(rs0))
# control: continue standalone NLL
netN=mk(); opt=torch.optim.AdamW(netN.parameters(),lr=a.lr,weight_decay=1e-4); netN.train()
for it in range(a.nll_steps):
    l=nll_step_loss(netN); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(netN.parameters(),2.0); opt.step()
netN.eval(); eval_arm('nll_continued_rs1',netN,1.0)
with torch.no_grad():
    best=None
    for rs in (1,2,4,8,16,32):
        torch.manual_seed(1); l=np.mean([rollout_loss(netN,40,rs)[0].item() for _ in range(6)])
        if best is None or l<best[0]: best=(l,rs)
res['rs_nll_cont']=best[1]; eval_arm(f'nll_continued_rs{best[1]}',netN,float(best[1]))
# rollout supervision, a.epochs epochs x (384 flights * wpf windows)/bs iterations; dropout off (eval mode) for stable filter
netR=mk(); netR.eval(); opt=torch.optim.AdamW(netR.parameters(),lr=a.lr,weight_decay=1e-4); iters=a.epochs*(len(ids)*a.wpf//a.bs)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,iters)
for it in range(iters):
    nupd=40 if it%2==0 else 80
    l,e=rollout_loss(netR,nupd); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(netR.parameters(),2.0); opt.step(); sch.step()
    if it%20==0: print('rollout',it,iters,l.item(),e[:,-1].mean().item(),time.time()-t0,flush=True)
eval_arm('rollout_sup',netR,1.0)
torch.save(netR.state_dict(),D+f'res/{a.tag}_rollout.pt'); res['train_s']=time.time()-t0
json.dump(res,open(D+f'res/{a.tag}.json','w'),indent=1)
