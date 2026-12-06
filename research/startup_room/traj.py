import sys,glob,json,numpy as np,os
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
RD='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
R=RD+'snace_residual_motion/dataset/'
ts=[0.1,0.25,0.5,0.75,1,1.5,2,3,5]
for fid in sorted(os.listdir(RD+'forensics/d3v3')):
    if fid[7:9]!='ro':continue
    L=glob.glob(RD+'forensics/d3v3/'+fid+'/report-solution/logs/*/')[0]
    ep=read_episode(R+'val90_pool/%s.zip'%fid);g=ep.ground_truth_state();gt=np.asarray(ep.ground_truth_twist())
    est=np.loadtxt(L+'estimate.tum');tw=np.loadtxt(L+'twist.txt');n=min(len(g),len(est))
    t=est[:n,0]-est[0,0];e=np.linalg.norm(est[:n,1:4]-g[:n,:3],axis=1);dv=np.linalg.norm(tw[:n,1:4]-gt[:n,:3],axis=1)
    sp=np.linalg.norm(gt[:n,:3],axis=1)
    ix=[np.searchsorted(t,s) for s in ts]
    print(fid[-7:],ep.meta['flight']['start'][:3],'spd %.2f'%sp[0],'pe',' '.join('%.2f'%e[i] for i in ix),'| dv',' '.join('%.2f'%dv[i] for i in ix),'| rmsall %.2f'%np.sqrt((e**2).mean()))
