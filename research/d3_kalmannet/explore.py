import numpy as np,glob,json
SD='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/health_v3/post_a2_shards_v3/'
for sp in ('train','val90'):
    fs=sorted(glob.glob(SD+sp+'/*.npz')); gap=[];pm=[];ch=[];n=[]
    for f in fs[:60]:
        z=np.load(f); gap.append((z['endpoint_ns'][:-1]!=z['anchor_ns'][1:]).sum()); pm.append(z['prior_mask'].mean(0)); n.append(len(z['anchor_ns']))
        dt=(z['endpoint_ns']-z['anchor_ns'])/1e9; ch.append(dt.mean())
    print(sp,len(fs),'gaps',np.mean(gap),'maskmean',np.mean(pm,0),'n',np.mean(n),'dt',np.mean(ch))
z=np.load(fs[0]); print(z['anchor_ns'][:4],z['endpoint_ns'][:4]); print(z['prior_body_m'][50],z['gt_delta_ref_m'][50],z['R_anchor_to_ref'][50])
# chain error
R=z['R_anchor_to_ref'];pb=z['prior_body_m'][:,0];gd=z['gt_delta_ref_m']
dp=np.einsum('nij,nj->ni',R,pb); print('step err rms',np.sqrt(((dp-gd)**2).sum(1).mean()), 'gt step rms',np.sqrt((gd**2).sum(1).mean()))
