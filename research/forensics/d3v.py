import sys,glob,json,numpy as np,os
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench');sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics')
from viobench.tools.datasets.storage import read_episode
from d1 import quat
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/'
def ac(e,k): return float((e[:-k]*e[k:]).sum()/(e**2).sum()) if len(e)>k else np.nan
per=[]
for d in sorted(glob.glob('d3v3/*')):
    fid=d.split('/')[-1]
    if not os.path.exists(d+'/report-solution/report.json'):continue
    f=glob.glob(d+'/report-solution/logs/*/stderr.txt')[0]
    P=[];W=[]
    for l in open(f):
        if l.startswith('DS_POST'):P.append([float(x) for x in l.split()[1:]])
        elif l.startswith('DS_ROW'):W.append([float(x) for x in l.split()[1:]])
    P=np.array(P)[1:];W=np.array(W)   # drop frame-0 init post
    assert len(P)==len(W) and (P[:,0]==W[:,0]).all(),(fid,len(P),len(W))
    ep=read_episode(R+'val90_pool/%s.zip'%fid);g=ep.ground_truth_state();Rg=quat(g[:,3:7]);Rbc=ep.T_body_camera[:3,:3]
    vb=np.einsum('nij,nj->ni',Rg,g[:,7:10])@Rbc.T
    fr=P[:,0].astype(int)
    vg=vb[fr];vpost=P[:,4:7];vpre=W[:,21:24]
    per.append(dict(fid=fid,env=fid[7:9],post=vpost-vg,pre=vpre-vg,used=W[:,31],age=None,pm_v=np.linalg.norm(P[:,10:13],axis=1),pm_p=np.linalg.norm(P[:,7:10],axis=1),
                    spd=np.linalg.norm(vg,axis=1)))
used=np.concatenate([p['used'] for p in per]);q=np.quantile(used,[1/3,2/3])
out={'terciles_win_used':q.tolist(),'nflights':len(per)}
def frac(sel):
    n=wb=sp=se=nch=wbc=0
    for p in per:
        m=sel(p)
        if not m.any():continue
        a=np.linalg.norm(p['post'][m],axis=1);b=np.linalg.norm(p['pre'][m],axis=1)
        ch=np.linalg.norm(p['post'][m]-p['pre'][m],axis=1)>1e-9
        n+=len(a);wb+=(a<b).sum();sp+=(a**2).sum();se+=(b**2).sum();nch+=ch.sum();wbc+=((a<b)&ch).sum()
    return dict(n=int(n),frac_changed=float(nch/n),frac_post_better_all=float(wb/n),frac_better_given_changed=float(wbc/max(nch,1)),rms_post=float(np.sqrt(sp/n)),rms_pre=float(np.sqrt(se/n)))
fr_t={}
for env in ['fo','ro','wa','ALL']:
    e=lambda p,env=env:(np.ones(len(p['used']),bool) if env in('ALL',p['env']) else np.zeros(len(p['used']),bool))
    fr_t[env]=frac(e)
    for nm,lo,hi in [('low',-1,q[0]),('mid',q[0],q[1]),('high',q[1],1e9)]:
        fr_t[env+'_'+nm]=frac(lambda p,e=e,lo=lo,hi=hi:e(p)&(p['used']>lo)&(p['used']<=hi))
out['frac_vel']=fr_t
bias={}
for env in ['fo','ro','wa','ALL']:
    P=[p for p in per if env in('ALL',p['env'])]
    ev=np.concatenate([p['post'] for p in P]);epre=np.concatenate([p['pre'] for p in P])
    d=dict(post_mean=ev.mean(0).tolist(),pre_mean=epre.mean(0).tolist(),post_rms=float(np.sqrt((ev**2).sum(1).mean())),pre_rms=float(np.sqrt((epre**2).sum(1).mean())),
           post_mean_norm=float(np.linalg.norm(ev.mean(0))),
           pooled_bias_energy=float((ev.mean(0)**2).sum()/(ev**2).sum(1).mean()),
           per_flight_bias_energy=float(np.mean([(p['post'].mean(0)**2).sum()/(p['post']**2).sum(1).mean() for p in P])),
           per_flight_mean_norm=float(np.mean([np.linalg.norm(p['post'].mean(0)) for p in P])))
    for nm in ['post','pre']:
        d['ac_'+nm]={str(k):float(np.nanmean([ac(p[nm],k) for p in P])) for k in [1,4,8,20,40]}
        d['acc_'+nm]={str(k):float(np.nanmean([ac(p[nm]-p[nm].mean(0),k) for p in P])) for k in [1,4,8,20,40]}
    # A2 correction autocorr (post-pre)
    d['ac_corr']={str(k):float(np.nanmean([ac(p['post']-p['pre'],k) for p in P])) for k in [1,4,8,20,40]}
    bias[env]=d
out['bias']=bias
# random-walk check: integrate post vel error? position error growth already in d1; here: Spearman of |err| vs pm_v
from scipy.stats import spearmanr
out['spearman_velerr_vs_pmvsd']=float(spearmanr(np.concatenate([np.linalg.norm(p['post'],axis=1) for p in per]),np.concatenate([p['pm_v'] for p in per]))[0])
out['spearman_velerr_vs_used']=float(spearmanr(np.concatenate([np.linalg.norm(p['post'],axis=1) for p in per]),used)[0])
out['spearman_velerr_vs_speed']=float(spearmanr(np.concatenate([np.linalg.norm(p['post'],axis=1) for p in per]),np.concatenate([p['spd'] for p in per]))[0])
json.dump(out,open('d3v.json','w'),indent=1)
for k,v in fr_t.items():print(k,{a:round(b,3) for a,b in v.items()})
for k,v in bias.items():print(k,json.dumps(v)[:1500])
print({k:out[k] for k in out if k.startswith('spear')})
