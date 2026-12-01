"""train.py : per-observation pixel-error model. usage: train.py TAG USE_PATCH USE_KR EPOCHS"""
import sys,glob,numpy as np,torch,torch.nn as nn,json
from metrics import auroc
from scipy.stats import spearmanr
tag,upatch,ukr,EP=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
torch.manual_seed(0);np.random.seed(0)
def load(d):
    P=[];A=[];F=[];E=[];K=[];T=[]
    for i,f in enumerate(sorted(glob.glob(d+'/*.npz'))):
        z=np.load(f)
        if len(z['e'])==0:continue
        P.append(z['pc']);A.append(z['pa']);F.append(z['f']);E.append(z['e']);K.append(z['kr']);T.append(np.full(len(z['e']),i))
    return [np.concatenate(x) for x in (P,A,F,E,K,T)]
tr=load('data/tp96');va=load('data/val90')
def scal(F,K):
    F=F.copy();F[:,1]=np.log(F[:,1]);cols=[F]
    cols=[np.log1p(np.abs(F))*np.sign(F)]  # compress
    if ukr:cols.append(np.log1p(K)[:,None])
    return np.concatenate(cols,1).astype(np.float32)
Xs=scal(tr[2],tr[4]);mu,sd=Xs.mean(0),Xs.std(0)+1e-6
def prep(D):
    S=torch.tensor((scal(D[2],D[4])-mu)/sd)
    def pn(p):
        p=p.astype(np.float32);return torch.tensor((p-p.mean((1,2),keepdims=True))/(p.std((1,2),keepdims=True)+4))
    pa=torch.stack([pn(D[0]),pn(D[1])],1)
    return pa,S,torch.tensor(np.log(D[3]+0.05),dtype=torch.float32),torch.tensor(D[3]>2,dtype=torch.float32)
ptr,Str,ytr,ctr=prep(tr);pva,Sva,yva,cva=prep(va)
# hold out 8 train flights for early stopping
fl=np.unique(tr[5]);ho=np.isin(tr[5],fl[::12]);hot=torch.tensor(ho)
class Net(nn.Module):
    def __init__(s,ns):
        super().__init__()
        s.cnn=nn.Sequential(nn.Conv2d(2,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,48,3,padding=1,stride=2),nn.ReLU(),nn.Conv2d(48,64,3,padding=1,stride=2),nn.ReLU(),nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(256,64),nn.ReLU()) if upatch else None
        s.mlp=nn.Sequential(nn.Linear(ns+(64 if upatch else 0),128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,2))
    def forward(s,p,x):
        h=torch.cat([s.cnn(p),x],1) if upatch else x
        return s.mlp(h)
dev='cuda';net=Net(Str.shape[1]).to(dev);opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4)
idx=torch.where(~hot)[0];sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=EP*((len(idx)+2047)//2048))
def pred(p,S):
    net.eval();o=[]
    with torch.no_grad():
        for i in range(0,len(S),8192):o.append(net(p[i:i+8192].to(dev),S[i:i+8192].to(dev)).cpu())
    net.train();return torch.cat(o)
best=(-1,None)
for ep in range(EP):
    perm=idx[torch.randperm(len(idx))]
    for i in range(0,len(perm),2048):
        b=perm[i:i+2048];o=net(ptr[b].to(dev),Str[b].to(dev))
        loss=nn.functional.smooth_l1_loss(o[:,0],ytr[b].to(dev),beta=0.5)+nn.functional.binary_cross_entropy_with_logits(o[:,1],ctr[b].to(dev))
        opt.zero_grad();loss.backward();opt.step();sched.step()
    o=pred(ptr[hot],Str[hot]);a=auroc(ctr[hot].numpy()>0,o[:,1].numpy())
    if a>best[0]:best=(a,{k:v.clone() for k,v in net.state_dict().items()})
    print(ep,'holdout auroc',round(a,4),flush=True)
net.load_state_dict(best[1]);o=pred(pva,Sva).numpy();e=va[3];y=e>2
r=dict(tag=tag,patch=upatch,kr=ukr,n_val=len(e),auroc_gt2=float(auroc(y,o[:,1])),auroc_gt2_reg=float(auroc(y,o[:,0])),spearman_logE=float(spearmanr(e,o[:,0])[0]),
 base_kr_auroc=float(auroc(y,va[4])),base_kr_spearman=float(spearmanr(e,va[4])[0]),auroc_gt1=float(auroc(e>1,o[:,1])),base_kr_auroc_gt1=float(auroc(e>1,va[4])))
print(json.dumps(r));open(f'logs/res_{tag}.json','w').write(json.dumps(r))
torch.save({'sd':best[1],'mu':mu,'sdv':sd,'cfg':[upatch,ukr]},f'model_{tag}.pt')
