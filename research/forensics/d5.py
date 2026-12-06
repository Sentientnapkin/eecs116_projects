import glob,json,numpy as np
B='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/health_v3/post_a2_shards_v3/val90/'
d1={x['id']:x for x in json.load(open('d1.json'))}
rat=[];pr=[];ac=[];env=[]
for f in sorted(glob.glob(B+'*.npz')):
    fid=f.split('/')[-1][:-4];z=np.load(f);R=z['R_anchor_to_ref'].astype(float);gt=z['gt_delta_ref_m'].astype(float)
    post=np.einsum('nij,nj->ni',R,z['prior_body_m'][:,0].astype(float));e=post-gt   # in ref frame
    N=len(e);s2=(e**2).sum(1).mean()
    # RW prediction (white increments): rms over t of sqrt(k*s2)
    pr.append(np.sqrt(s2*(N+1)/2));ac.append(d1[fid]['ate']);env.append(fid[7:9])
    cs=np.cumsum(e,0);rat.append(np.sqrt((cs**2).sum(1).mean()))   # actual integrated window error (ref frame)
pr=np.array(pr);ac=np.array(ac);rat=np.array(rat);env=np.array(env)
out={'pred_rw_ate_mean':float(pr.mean()),'ate_mean':float(ac.mean()),'integrated_window_err_rms_mean':float(rat.mean()),'corr_pred_vs_ate':float(np.corrcoef(pr,ac)[0,1]),
     'ratio_ate_over_pred_mean':float((ac/pr).mean())}
for e in ['fo','ro','wa']:out[e]={'pred':float(pr[env==e].mean()),'ate':float(ac[env==e].mean())}
b=np.array([x['bin_rms'] for x in d1.values()]);out['bin_rms_mean']=b.mean(0).tolist();out['bin_rms_mean_sq']=(np.sqrt((b**2).mean(0))).tolist()
# slope of log(rms) vs log(t) across 6 equal bins
t=(np.arange(6)+0.5);sl=np.polyfit(np.log(t),np.log(np.sqrt((b**2).mean(0))),1)[0];out['loglog_slope_bins']=float(sl)
sc=np.array([x['scale'] for x in d1.values()]);out['sim3_scale_mean']=float(sc.mean());out['sim3_scale_std']=float(sc.std());out['sim3_scale_absdev_mean']=float(np.abs(sc-1).mean())
# early (first 3s) rms vs later per env
json.dump(out,open('d5.json','w'),indent=1);print(json.dumps(out,indent=1))
