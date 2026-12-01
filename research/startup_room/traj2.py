import sys,glob,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench');sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics')
from viobench.tools.datasets.storage import read_episode
from d1 import quat
RD='/data/backups/rganapa/Sebastian/eecs116_projects/research/';R=RD+'snace_residual_motion/dataset/'
ts=[0.1,0.25,0.5,0.75,1,1.5,2,3]
for s in sys.argv[1:]:
    fid='s3v3va-ro-'+s;L=glob.glob(RD+'forensics/d3v3/'+fid+'/report-solution/logs/*/')[0]
    ep=read_episode(R+'val90_pool/%s.zip'%fid);g=ep.ground_truth_state();gt=np.asarray(ep.ground_truth_twist())
    est=np.loadtxt(L+'estimate.tum');tw=np.loadtxt(L+'twist.txt');n=min(len(g),len(est));t=est[:n,0]-est[0,0]
    Re=quat(est[:n,4:8]);Rg=quat(g[:n,3:7]);cw=ep.camera_poses_world();Rw=quat(cw[:1,3:7])[0];Dw=(Rw@Re)@np.swapaxes(Rw@Rg,1,2)
    tilt=np.degrees(np.arccos(np.clip(Dw[:,2,2],-1,1)));yaw=np.degrees(np.arctan2(Dw[:,1,0]-Dw[:,0,1],Dw[:,0,0]+Dw[:,1,1]))
    ix=[np.searchsorted(t,x) for x in ts]
    # velocity in cam0 axes
    ve=np.einsum('nij,nj->ni',Rg,tw[:n,1:4]);vg=np.einsum('nij,nj->ni',Rg,gt[:n,:3])
    print(s,'tilt',' '.join('%.1f'%tilt[i] for i in ix),'yaw',' '.join('%.1f'%yaw[i] for i in ix))
    print('  vg',' '.join('%.2f,%.2f,%.2f'%tuple(vg[i]) for i in ix));print('  ve',' '.join('%.2f,%.2f,%.2f'%tuple(ve[i]) for i in ix))
