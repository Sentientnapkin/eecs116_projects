import numpy as np,glob,os,json
F=sorted(glob.glob('res/gt_v90/*.npy')); eps=[os.path.basename(f)[:-4] for f in F]
Ls=[np.load(f) for f in F]; A=np.concatenate(Ls); E=np.concatenate([[i]*len(l) for i,l in enumerate(Ls)])
cls=np.array([eps[i].split('-')[1] for i in E])
gt=A[:,18]; ok=np.isfinite(gt)&(A[:,2]==1)&(gt>0)  # accepted tracks only
rmsf=A[:,4]; asg=np.maximum(0.6,rmsf)  # assumed sigma (px)
X=dict(lrms=np.log(rmsf+0.05),par=np.log(A[:,5]+0.1),dep=np.log(A[:,7]+0.1),lrat=np.log(A[:,9]+1e-9),h2=np.log(A[:,10]+1e-9),n=A[:,1],nis=np.log(A[:,3]+0.01),dr=np.log((A[:,6]+.1)/(A[:,7]+.1)))
names=list(X); Z=np.stack([X[k] for k in names],1)
print('N accepted',ok.sum()); print('median gt',np.median(gt[ok]),'median assumed',np.median(asg[ok]))
y=np.log(gt[ok]/asg[ok]); print('log(gt/assumed): mean %.3f sd %.3f'%(y.mean(),y.std()))
tr=ok&(E%2==0); te=ok&(E%2==1)
mu,sd=Z[tr].mean(0),Z[tr].std(0); Zs=(Z-mu)/sd
def fit(cols,lab):
    c=[names.index(k) for k in cols]; M=np.c_[np.ones(len(Zs)),Zs[:,c]]
    yy=np.log(gt/asg); w=np.linalg.lstsq(M[tr],yy[tr],rcond=None)[0]
    r2=lambda m:1-((yy[m]-M[m]@w)**2).sum()/((yy[m]-yy[m].mean())**2).sum()
    print(lab,cols,'R2 train %.3f test %.3f'%(r2(tr),r2(te)),np.round(w,3)); return w
fit([],'const'); 
for k in names: fit([k],'one')
w=fit(names,'all'); fit(['lrms','par','dep','lrat','n'],'sub')
for c in ['forest','room','warehouse']:
    m=ok&(cls==('fo' if c=='forest' else 'ro' if c=='room' else 'wa')); print(c,m.sum(),'median gt %.3f assumed %.3f ratio-mean %.3f'%(np.median(gt[m]),np.median(asg[m]),np.exp(np.log(gt[m]/asg[m]).mean())))
# binned ratio by feature
for k in ['par','dep','lrat','n']:
    v=X[k][ok]; q=np.quantile(v,[0,.2,.4,.6,.8,1]); print(k,[ '%.2f'%np.exp(np.log(gt[ok]/asg[ok])[(v>=q[i])&(v<=q[i+1])].mean()) for i in range(5)], np.round(q,2))
print('--- final fit all flights, cols lrms,par,dep,lrat')
c=[names.index(k) for k in ['lrms','par','dep','lrat']]
mu,sd=Z[ok].mean(0),Z[ok].std(0); Zs=(Z-mu)/sd; M=np.c_[np.ones(len(Zs)),Zs[:,c]]; yy=np.log(gt/asg)
w=np.linalg.lstsq(M[ok],yy[ok],rcond=None)[0]; print('w',np.round(w,4)); 
for k in ['par','dep','lrat']: i=names.index(k); print(k,'mu %.4f sd %.4f'%(mu[i],sd[i]))
# also fit by class
for cc in ['fo','ro','wa']:
    m=ok&(cls==cc); w2=np.linalg.lstsq(M[m],yy[m],rcond=None)[0]; print(cc,np.round(w2,3))
