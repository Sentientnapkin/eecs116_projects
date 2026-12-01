import glob,json,numpy as np
B='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/'
rows=[]
def ac(e,k):  # normalized vector autocorr
    return float((e[:-k]*e[k:]).sum()/ (e**2).sum()) if len(e)>k else np.nan
per=[]
for f in sorted(glob.glob(B+'health_v3/post_a2_shards_v3/val90/*.npz')):
    fid=f.split('/')[-1][:-4];env=fid[7:9];z=np.load(f)
    R=z['R_anchor_to_ref'].astype(float);gt=z['gt_delta_ref_m'].astype(float)
    post=np.einsum('nij,nj->ni',R,z['prior_body_m'][:,0].astype(float));pre=np.einsum('nij,nj->ni',R,z['prior_body_m'][:,2].astype(float))
    ep,ee=(post-gt),(pre-gt)  # signed errors (ref frame) of displacement per 0.25s
    gf=z['global_features'];used=np.expm1(gf[:,32]);pm=gf[:,43]
    per.append(dict(fid=fid,env=env,ep=ep,ee=ee,used=used,pm=pm,corr=post-pre,R=R))
allused=np.concatenate([p['used'] for p in per]);q=np.quantile(allused,[1/3,2/3]);print('used terciles',q)
out={'terciles_win_used':q.tolist()}
def stats(sel_fn,label):
    n=0;win=0;sp=0;se=0;nch=0;wbc=0
    for p in per:
        m=sel_fn(p)
        if m.sum()==0:continue
        a=np.linalg.norm(p['ep'][m],axis=1);b=np.linalg.norm(p['ee'][m],axis=1)
        ch=np.linalg.norm(p['ep'][m]-p['ee'][m],axis=1)>1e-5
        n+=len(a);win+=(a<b).sum();sp+=(a**2).sum();se+=(b**2).sum();nch+=ch.sum();wbc+=((a<b)&ch).sum()
    return dict(n=int(n),frac_changed=float(nch/n),frac_better_given_changed=float(wbc/max(nch,1)),frac_post_better=float(win/n),rms_post=float(np.sqrt(sp/n)),rms_pre=float(np.sqrt(se/n)))
tab={}
for env in ['fo','ro','wa','ALL']:
    e=lambda p,env=env:np.ones(len(p['used']),bool) if env=='ALL' or p['env']==env else np.zeros(len(p['used']),bool)
    tab[env]=stats(e,env)
    for name,lo,hi in [('low',-1,q[0]),('mid',q[0],q[1]),('high',q[1],1e9)]:
        tab[env+'_'+name]=stats(lambda p,e=e,lo=lo,hi=hi:e(p)&(p['used']>lo)&(p['used']<=hi),'')
out['frac']=tab
# bias & autocorr (post error velocity = ep/0.25), body frame signed mean per env
dt=0.25;bias={}
for env in ['fo','ro','wa','ALL']:
    P=[p for p in per if env=='ALL' or p['env']==env]
    ev=np.concatenate([np.einsum('nji,nj->ni',p['R'],p['ep'])/dt for p in P]);ec=np.concatenate([np.einsum('nji,nj->ni',p['R'],p['corr'])/dt for p in P])
    ere=np.concatenate([np.einsum('nji,nj->ni',p['R'],p['ee'])/dt for p in P])
    # world-ish ref axes
    evr=np.concatenate([p['ep']/dt for p in P])
    d=dict(post_vel_err_body_mean=ev.mean(0).tolist(),post_vel_err_body_rms=float(np.sqrt((ev**2).sum(1).mean())),
           pre_vel_err_body_mean=ere.mean(0).tolist(),pre_vel_err_body_rms=float(np.sqrt((ere**2).sum(1).mean())),
           a2_corr_body_mean=ec.mean(0).tolist(),a2_corr_rms=float(np.sqrt((ec**2).sum(1).mean())),
           post_vel_err_ref_mean=evr.mean(0).tolist(),
           bias_energy_frac_body=float((ev.mean(0)**2).sum()/(ev**2).sum(1).mean()),
           bias_energy_frac_ref=float((evr.mean(0)**2).sum()/(evr**2).sum(1).mean()))
    # per-flight mean-vector energy fraction (flight persistent bias)
    pf=[((p['ep']/dt).mean(0)**2).sum()/((p['ep']/dt)**2).sum(1).mean() for p in P];d['per_flight_ref_bias_energy_frac']=float(np.mean(pf))
    for nm,key in [('post_err','ep'),('a2_corr','corr')]:
        d['ac_'+nm]={str(k):float(np.nanmean([ac(p[key],k) for p in P])) for k in [1,4,8,20,40]}
        d['ac_'+nm+'_centered']={str(k):float(np.nanmean([ac(p[key]-p[key].mean(0),k) for p in P])) for k in [1,4,8,20,40]}
    bias[env]=d
out['bias']=bias
json.dump(out,open('/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/d3.json','w'),indent=1)
for k,v in tab.items():print(k,{a:round(b,3) for a,b in v.items()})
for k,v in bias.items():print(k,json.dumps(v)[:900])
