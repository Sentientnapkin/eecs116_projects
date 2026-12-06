import sys,glob,json,numpy as np,os
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench');sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics')
from viobench.tools.datasets.storage import read_episode
from d1 import quat
RD='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
R=RD+'snace_residual_motion/dataset/'
out=[]
for d in sorted(glob.glob(RD+'forensics/d3v3/*')):
    fid=d.split('/')[-1]
    L=glob.glob(d+'/report-solution/logs/*/')
    if not L or not os.path.exists(L[0]+'estimate.tum'):continue
    ep=read_episode(R+'val90_pool/%s.zip'%fid);g=ep.ground_truth_state();T=ep.frame_times
    est=np.loadtxt(L[0]+'estimate.tum');tw=np.loadtxt(L[0]+'twist.txt')
    n=min(len(g),len(est));est=est[:n];g=g[:n];tw=tw[:n]
    gt=np.asarray(ep.ground_truth_twist())[:n]
    pe=est[:,1:4];pg=g[:,:3];e=pe-pg
    Re=quat(est[:,4:8]);Rg=quat(g[:,3:7]);Dw=Re@np.swapaxes(Rg,1,2)
    # camera0 world z: use world R of cam0
    cw=ep.camera_poses_world();Rw=quat(cw[:1,3:7])[0];Dw=(Rw@Re)@np.swapaxes(Rw@Rg,1,2)
    yaw=np.degrees(np.arctan2(Dw[:,1,0]-Dw[:,0,1],Dw[:,0,0]+Dw[:,1,1]));tilt=np.degrees(np.arccos(np.clip(Dw[:,2,2],-1,1)))
    # velocity error in camera0 frame: est twist in cam k axes -> rotate to cam0
    ve=tw[:,1:4];vg=gt[:,:3]
    dv=np.linalg.norm(ve-vg,axis=1);sp=np.linalg.norm(vg,axis=1)
    t=est[:,0]-est[0,0]
    def at(a,s):return float(a[np.searchsorted(t,s)])
    def rms(a,s0,s1):
        m=(t>=s0)&(t<s1);return float(np.sqrt((a[m]**2).mean()))
    pn=np.linalg.norm(e,axis=1)
    # error from integral of velocity error (cam0 frame)
    ivel=np.cumsum(np.einsum('nij,nj->ni',Rg,ve-vg)[:-1]*np.diff(t)[:,None],axis=0);ivel=np.vstack([[0,0,0],ivel])
    meta=ep.meta['flight']
    out.append(dict(id=fid,env=fid[7:9],start=str(meta.get('start')),spd0=float(sp[0]),
      pe=[at(pn,s) for s in(0.5,1,3,5,10)],rms3=rms(pn,0,3),rms10=rms(pn,0,10),rmsall=rms(pn,0,1e9),
      dv=[at(dv,s) for s in(0.1,1,3,10)],dv_rms3=rms(dv,0,3),tilt=[at(tilt,s) for s in(0.1,1,3,10)],yaw=[at(yaw,s) for s in(0.1,1,3,10)],
      ivel3=float(np.linalg.norm(ivel[np.searchsorted(t,3)])),e3=e[np.searchsorted(t,3)].tolist(),iv3=ivel[np.searchsorted(t,3)].tolist(),
      gtspeed=[at(sp,s) for s in (0.1,3,10)]))
json.dump(out,open('diag.json','w'))
