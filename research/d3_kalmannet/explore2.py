import numpy as np,glob,os
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac/data/'
SD='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/health_v3/post_a2_shards_v3/'
fs=sorted(glob.glob(SD+'val90/*.npz'))[:6]+sorted(glob.glob(SD+'train/*.npz'))[:4]
for f in fs:
    fid=os.path.basename(f)[:-4]; sp='val90' if 'va-' in fid else 'train1500'
    z=np.load(f); d=np.load(P+f'{sp}/{fid}.npz'); t=d['t']
    R=z['R_anchor_to_ref']; a0=z['anchor_ns'][0]/1e9
    i0=np.searchsorted(t,a0)
    print(fid,'t0',t[0],'len',len(t),'a0',a0,'i0',i0,'dt',np.diff(t[:5]), end=' ')
    # gravity in ref from first 0.5s of windows 0-1
    f_mean=d['acc'][i0:i0+100].mean(0); g_ref=-(R[0]@f_mean)
    print('gref',np.round(g_ref,2),'|f|',np.linalg.norm(f_mean).round(2),'gyro',np.abs(d['gyro'][i0:i0+100]).mean().round(3),'v0',np.linalg.norm(d['v'][i0]).round(2))
