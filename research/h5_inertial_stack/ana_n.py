"""Step1 pre-check: is IMU noise stationary w.r.t. motion? gyro residual std vs |w| bins, accel residual std vs |a| bins; bias random-walk increments."""
import sys,glob,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices, rotation_vectors
def mm(x,k):
    cs=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x]),0); n=len(x); i=np.arange(n); lo=np.clip(i-k,0,n); hi=np.clip(i+k+1,0,n); return (cs[hi]-cs[lo])/(hi-lo)[:,None]
zs=sorted(glob.glob('/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61/*.zip'))[::3]
Gw=[];Ga=[];Wn=[];An=[]
for z in zs:
    e=read_episode(z,frames='none'); gt=e.ground_truth; tg=gt[:,0]; imu=e.imu; ti=imu[:,0]; h=0.005
    body=lambda t: poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(t,tg[0],tg[-1])))
    sel=(ti-h>=tg[0])&(ti+h<=tg[-1]); ts=ti[sel]; Tm,T0,Tp=body(ts-h),body(ts),body(ts+h)
    w=rotation_vectors(np.swapaxes(Tm[:,:3,:3],1,2)@Tp[:,:3,:3])/(2*h)
    rg=imu[sel,4:7]-w; rg=rg-mm(rg,100)
    ra=imu[sel,1:3]   # body xy specific force true=0
    ra=ra-mm(ra,100)
    Gw.append(rg); Wn.append(np.linalg.norm(w,axis=1)); Ga.append(ra)
    a=(Tp[:,:3,3]-2*T0[:,:3,3]+Tm[:,:3,3])/h**2; An.append(np.linalg.norm(a,axis=1))
Gw=np.vstack(Gw);Ga=np.vstack(Ga);Wn=np.concatenate(Wn);An=np.concatenate(An)
qs=np.quantile(Wn,[0,.25,.5,.75,.95,1.0]); print('gyro resid std vs |w| quantile bins',[ (round(qs[i],2),round(float(Gw[(Wn>=qs[i])&(Wn<=qs[i+1])].std()),4)) for i in range(5)])
qs=np.quantile(An,[0,.25,.5,.75,.95,1.0]); print('accel-xy resid std vs |a| bins',[ (round(qs[i],2),round(float(Ga[(An>=qs[i])&(An<=qs[i+1])].std()),4)) for i in range(5)])
# whiteness: lag-1 autocorr
print('gyro lag1 autocorr',float(np.mean([np.corrcoef(Gw[1:,i],Gw[:-1,i])[0,1] for i in range(3)])),'accel-xy lag1',float(np.mean([np.corrcoef(Ga[1:,i],Ga[:-1,i])[0,1] for i in range(2)])))
