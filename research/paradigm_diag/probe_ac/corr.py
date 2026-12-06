"""corr.py TAG : correlation of IMU-net 0.25s displacement error with the production (post-A2 filter) K5 displacement error on val90 anchors; optimal-fusion gain."""
import sys,json,numpy as np
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac/'
sd='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/post_a2_shards_v3/val90/'
tag=sys.argv[1]; o=np.load(D+f'res/{tag}_anchor.npy',allow_pickle=True).item()
EI,EP,EQ,FR,EN,fr_mismatch=[],[],[],[],[],[]
for fid,r in o.items():
    s=np.load(sd+fid+'.npz'); ok=r['ok']
    Rr=s['R_anchor_to_ref'][ok].astype(np.float64)
    gt_b=np.einsum('nji,nj->ni',Rr,s['gt_delta_ref_m'][ok])           # GT displacement in filter anchor-body (shard frame)
    mine=r['gt'][:,3:6]/4; fr_mismatch.append(np.linalg.norm(gt_b-mine,axis=1)); 
    e_imu=r['pred'][:,3:6]/4-mine                                      # IMU net error (my body frame, GT-attitude based)
    e_prod=s['prior_body_m'][ok,0]-gt_b                                # production post-A2 filter error (shard frame)
    e_pre=s['prior_body_m'][ok,2]-gt_b                                 # pre-A2 filter error
    sp=np.linalg.norm(mine,axis=1)
    EI.append(e_imu);EP.append(e_prod);EQ.append(e_pre);EN.append(np.full(len(e_imu),fid.split('-')[1]));FR.append(sp)
EI,EP,EQ,EN,SP=map(np.concatenate,(EI,EP,EQ,EN,FR)); fm=np.concatenate(fr_mismatch)
def stats(m):
    a,b,c=EI[m],EP[m],EQ[m]
    cc=np.corrcoef(a.ravel(),b.ravel())[0,1]; ccm=np.corrcoef(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))[0,1]
    ccq=np.corrcoef(a.ravel(),c.ravel())[0,1]
    d=a-b; w=-(b*d).sum()/(d*d).sum(); fused=b+w*d      # optimal scalar blend e = b + w(a-b)
    rm=lambda x:float(np.sqrt((x**2).sum(1).mean()))
    return dict(n=int(m.sum()),corr_comp=float(cc),corr_mag=float(ccm),corr_vs_preA2=float(ccq),rms_imu=rm(a),rms_prod=rm(b),rms_pre=rm(c),w_opt=float(w),rms_fused=rm(fused),fused_gain_pct=float(100*(1-rm(fused)/rm(b))))
out={'frame_mismatch_m_median':float(np.median(fm)),'frame_mismatch_m_p90':float(np.quantile(fm,0.9)),'all':stats(np.ones(len(EN),bool))}
for e,n in (('ro','R'),('fo','F'),('wa','Wh')): out[n]=stats(EN==e)
json.dump(out,open(D+f'res/{tag}_corr.json','w'),indent=1); print(json.dumps(out))
