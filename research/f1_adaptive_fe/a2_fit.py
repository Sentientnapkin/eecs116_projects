import numpy as np,json
def spearmanr(a,b):
    ra=np.argsort(np.argsort(a));rb=np.argsort(np.argsort(b));return np.corrcoef(ra,rb)[0,1],0
d=np.load('tab_v0.npz'); X=d['X']; fid=d['fid']; sc=np.array([f[7:9] for f in fid])
gA,gB,mA,mB,sp=X[:,1],X[:,2],X[:,3],X[:,4],X[:,5]
def st(off): return {k:X[:,off+i] for i,k in enumerate('k n0 n1 n2 cov1000 cov300 cov100 q5 q50 q95 z gE lines nfree free1000 freeweak gov'.split())}
S=st(6)  # features from the d1000 run
feat={'live':S['n2'],'surv':S['n1']/np.maximum(S['n0'],1),'cov1000':S['cov1000'],'cov100':S['cov100'],'cov_gap':S['cov100']-S['cov1000'],'contrast':S['q95']-S['q5'],'gE':S['gE'],'lines':S['lines'],'free1000':S['free1000'],'freeweak':S['freeweak'],'nfree':S['nfree']}
y=gB-gA; ym=mB-mA
out=[]
out.append('scene n | mean gA gB | mean mseA mseB | frac B<A | window-ATE-ish')
for s in ['ro','wa','fo','all']:
    m=(sc==s) if s!='all' else np.ones(len(sc),bool)
    out.append(f'{s} {m.sum()} | {gA[m].mean():.4f} {gB[m].mean():.4f} | {mA[m].mean():.4f} {mB[m].mean():.4f} | {(gB[m]<gA[m]).mean():.3f}')
out.append('\nSpearman(y=gB-gA, feature) per scene; (ym = mse diff)')
for s in ['ro','wa','fo']:
    m=sc==s; out.append(s+' '+' '.join(f'{k}:{spearmanr(v[m],y[m])[0]:+.3f}' for k,v in feat.items()))
out.append('\nmean y (m) by quartile of feature, per scene (Q1..Q4)')
for k in ['live','surv','cov1000','cov_gap','contrast','gE','lines','freeweak']:
    for s in ['ro','wa','fo']:
        m=sc==s; v=feat[k][m]; qs=np.quantile(v,[.25,.5,.75]); b=np.digitize(v,qs)
        out.append(f'{k:9s} {s} '+' '.join(f'{y[m][b==i].mean()*100:+.2f}cm' for i in range(4))+'  edges '+' '.join(f'{q:.2f}' for q in qs))
# CV gating
from numpy.linalg import solve
F=np.stack([(v-v.mean())/(v.std()+1e-9) for v in feat.values()],1); F=np.c_[F,np.ones(len(F))]
uf=np.unique(fid); rng=np.random.RandomState(0); fold={f:rng.randint(5) for f in uf}; fo=np.array([fold[f] for f in fid])
pred=np.zeros(len(y))
for k in range(5):
    tr=fo!=k; w=solve(F[tr].T@F[tr]+30*np.eye(F.shape[1]),F[tr].T@y[tr]); pred[~tr]=F[~tr]@w
out.append(f'\nlinear ridge CV R2 on y: {1-((y-pred)**2).sum()/((y-y.mean())**2).sum():.4f}  corr {np.corrcoef(y,pred)[0,1]:.3f}')
for s in ['ro','wa','fo','all']:
    m=(sc==s) if s!='all' else np.ones(len(sc),bool)
    gate=np.where(pred[m]<0,gB[m],gA[m]); orc=np.minimum(gA[m],gB[m])
    out.append(f'{s}: drift growth/window  A {gA[m].mean():.4f} B {gB[m].mean():.4f} gated {gate.mean():.4f} oracle {orc.mean():.4f}')
open('v0_summary.txt','w').write('\n'.join(out)); print('\n'.join(out))
