import glob,json,numpy as np,warnings,sys
warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import lightgbm as lgb
B='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/'
EXC=set(open('/data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/stage3/ids_excl_nb_twin.txt').read().split()) if __import__('os').path.exists('/data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/stage3/ids_excl_nb_twin.txt') else set()
print('excl ids',len(EXC))
def load(split):
    out=[]
    for f in sorted(glob.glob(B+'health_v3/post_a2_shards_v3/%s/*.npz'%split)):
        fid=f.split('/')[-1][:-4]
        if fid in EXC: continue
        z=np.load(f);out.append((fid,{k:z[k] for k in z.files}))
    return out
HS={1:4,5:20,10:40,20:80}
def samples(flights,H,stride):
    X=[];Y=[];G=[]
    for fid,z in flights:
        R=z['R_anchor_to_ref'].astype(np.float64);P=z['prior_body_m'][:,0].astype(np.float64);P1=z['prior_body_m'][:,1].astype(np.float64)
        gt=z['gt_delta_ref_m'].astype(np.float64);F=z['global_features'].astype(np.float64)*z['global_mask']
        est_ref=np.einsum('nij,nj->ni',R,P);cv_ref=np.einsum('nij,nj->ni',R,P1)
        n=len(F)
        for s in range(0,n-H+1,stride):
            sl=slice(s,s+H)
            e_ref=(gt[sl]-est_ref[sl]).sum(0)
            R0=R[s]
            e_b=R0.T@e_ref
            sb=R0.T@est_ref[sl].sum(0);cb=R0.T@cv_ref[sl].sum(0)
            f=F[sl]
            x=np.concatenate([f.mean(0),f[-1],f.std(0),sb,cb,[np.linalg.norm(sb),np.linalg.norm(cb)],[s*0.25]])
            X.append(x);Y.append(e_b);G.append(fid)
    return np.array(X),np.array(Y),np.array(G)
tr=load('train');va=load('val90');print(len(tr),len(va))
res={}
for hs,H in HS.items():
    Xt,Yt,Gt=samples(tr,H,max(H//2,1));Xv,Yv,Gv=samples(va,H,H)
    mu=Xt.mean(0);sd=Xt.std(0)+1e-6;Xt=(Xt-mu)/sd;Xv=(Xv-mu)/sd
    mt=np.linalg.norm(Yt,axis=1);mv=np.linalg.norm(Yv,axis=1)
    out={'ntr':len(Xt),'nva':len(Xv),'mag_rms_val':float(np.sqrt((mv**2).mean()))}
    # ridge alpha by group CV on train (signed+mag pooled score)
    best=None
    for a in [1,10,100,1000,10000]:
        sc=0
        for tri,tei in GroupKFold(4).split(Xt,groups=Gt):
            m=Ridge(alpha=a).fit(Xt[tri],np.c_[Yt[tri],mt[tri]]);p=m.predict(Xt[tei])
            sc+=np.mean((p-np.c_[Yt[tei],mt[tei]])**2)
        if best is None or sc<best[0]:best=(sc,a)
    a=best[1];out['ridge_alpha']=a
    def score(name,pS,pM):
        r2=lambda y,p:float(1-((y-p)**2).sum()/((y-y.mean())**2).sum())
        r2z=lambda y,p:float(1-((y-p)**2).sum()/((y)**2).sum())  # vs zero predictor
        cos=np.sum(pS*Yv,1)/(np.linalg.norm(pS,axis=1)*np.linalg.norm(Yv,axis=1)+1e-12)
        d={'R2_axis':[r2(Yv[:,i],pS[:,i]) for i in range(3)],'R2zero_axis':[r2z(Yv[:,i],pS[:,i]) for i in range(3)],'cos':float(cos.mean()),
           'mag_R2':r2(mv,pM),'mag_spearman':float(spearmanr(mv,pM)[0])}
        # flight bootstrap CI on mag spearman and signed R2 mean
        rng=np.random.default_rng(0);u=np.unique(Gv);idx={g:np.where(Gv==g)[0] for g in u};bs=[];bm=[]
        for _ in range(200):
            ii=np.concatenate([idx[g] for g in rng.choice(u,len(u))])
            bs.append(spearmanr(mv[ii],pM[ii])[0]);bm.append(np.mean([r2(Yv[ii,i],pS[ii,i]) for i in range(3)]))
        d['mag_spearman_ci']=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))];d['R2_axis_mean_ci']=[float(np.percentile(bm,2.5)),float(np.percentile(bm,97.5))]
        out[name]=d
    m=Ridge(alpha=a).fit(Xt,np.c_[Yt,mt]);p=m.predict(Xv);score('ridge',p[:,:3],p[:,3])
    pS=np.zeros_like(Yv)
    for i in range(3):
        g=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5,n_jobs=8,verbose=-1,random_state=0).fit(Xt,Yt[:,i]);pS[:,i]=g.predict(Xv)
    g=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=15,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=5,n_jobs=8,verbose=-1,random_state=0).fit(Xt,mt);pM=g.predict(Xv)
    score('lgbm',pS,pM)
    # magnitude using only Pm SD norm
    names=json.load(open(B+'health_v3/v3_features.json'))['global_features'];ni={n['name']:n['index'] for n in names}
    out['spearman_pm_pos_sd_mean']=float(spearmanr(mv,Xv[:,ni['pm_pos_sd_norm']])[0])
    res[hs]=out;print(hs,json.dumps(out)[:1200],flush=True)
json.dump(res,open('/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/d2.json','w'),indent=1)
