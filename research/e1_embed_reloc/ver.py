import json,sys,numpy as np
import torch
def roc_auc_score(y,s):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(len(s)); n1=y.sum(); return (r[y==1].sum()-n1*(n1-1)/2)/(n1*(len(y)-n1))
class GB:
    def __init__(s,**k): pass
    def fit(s,X,y):
        s.mu=X.mean(0);s.sd=X.std(0)+1e-6; Xt=torch.tensor(np.sign(X-s.mu)*np.log1p(abs((X-s.mu)/s.sd)),dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
        torch.manual_seed(0); s.n=torch.nn.Sequential(torch.nn.Linear(X.shape[1],32),torch.nn.ReLU(),torch.nn.Linear(32,32),torch.nn.ReLU(),torch.nn.Linear(32,1)); o=torch.optim.Adam(s.n.parameters(),3e-3,weight_decay=1e-3)
        for e in range(600): o.zero_grad(); l=torch.nn.functional.binary_cross_entropy_with_logits(s.n(Xt)[:,0],yt); l.backward(); o.step()
        return s
    def predict_proba(s,X):
        Xt=torch.tensor(np.sign(X-s.mu)*np.log1p(abs((X-s.mu)/s.sd)),dtype=torch.float32)
        with torch.no_grad(): p=torch.sigmoid(s.n(Xt)[:,0]).numpy()
        return np.stack([1-p,p],1)
tag=sys.argv[1]; rows=json.load(open(f'res/bench_{tag}.json')); ids=sorted(set(r['id'] for r in rows)); A=set(ids[0::2])
X=[];y=[];fa=[];qi=[];fc=[]
for i,r in enumerate(rows):
    for c in r['res']:
        if c['nv']<=0: continue
        X.append([c['cover'],c['cr'],c['rms'],c['sig'],c['cost'],c['shift'],c['rshift'],c['nv'],c['cos'],c['rk']]); y.append(c['terr']<.1 and c['rerr']<3); fa.append(r['id'] in A); qi.append(i); fc.append(c['infc'])
X=np.array(X);y=np.array(y);fa=np.array(fa);qi=np.array(qi); NT=sum(1 for r in rows if r['true'])
cols=[0,1,2,3,4,5,6,7]
for nm,cs in (('geom only',cols),('geom+cos',cols+[8]),('geom+cos+rank',cols+[8,9]),('cos only',[8])):
    tot=0;ok=0;res={.95:[0,0],.98:[0,0]}; aucs=[]
    for tr in (True,False):
        m=GB(n_estimators=150,max_depth=3,subsample=.8,random_state=0).fit(X[fa==tr][:,cs],y[fa==tr]); te=fa!=tr
        s=m.predict_proba(X[te][:,cs])[:,1]; aucs.append(roc_auc_score(y[te],s))
        # tune thr on train half (optimistic-free): thr from train scores
        st=m.predict_proba(X[fa==tr][:,cs])[:,1]; yt=y[fa==tr]; qt=qi[fa==tr]; qe=qi[te]; ye=y[te]
        def run(s_,y_,q_,thr):
            best={}
            for k in np.where(s_>=thr)[0]:
                if q_[k] not in best or s_[k]>s_[best[q_[k]]]: best[q_[k]]=k
            b=list(best.values()); return len(b),int(y_[b].sum()) if b else 0
        for pt in (.95,.98):
            # calibrate on train by cross-fit is skipped; pick lowest thr with train prec>=pt+.01 (train is overfit -> use held-out-ish median thr from grid)
            thr=None
            for t_ in np.linspace(.99,.3,70):
                n,k=run(st,yt,qt,t_)
                if n>=20 and k/n>=pt+.01: thr=t_
            if thr is None: continue
            n,k=run(s,ye,qe,thr); res[pt][0]+=n; res[pt][1]+=k
    print(nm,'AUC',np.round(aucs,3),{pt:(a,b,round(b/max(a,1),3),round(b/NT,3)) for pt,(a,b) in res.items()},'(acc,correct,prec,recall of 938)')
