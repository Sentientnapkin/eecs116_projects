"""Step0(a1): clean IMU-vs-GT regression per flight: gyro = (I+E) w_gt(t+td) + b ; accel = (I+Sa) f_gt + ba.  Offline, no filter."""
import sys,glob,json,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices, rotation_vectors
from lib import FL,group
def movmean(x,k):
    cs=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x]),0); n=len(x); i=np.arange(n); lo=np.clip(i-k,0,n); hi=np.clip(i+k+1,0,n); return (cs[hi]-cs[lo])/(hi-lo)[:,None]
def one(z):
    e=read_episode(z,frames='none'); gt=e.ground_truth; tg=gt[:,0]; imu=e.imu; ti=imu[:,0]; h=0.005
    def body(t): return poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(t,tg[0],tg[-1])))
    sel=(ti-h-0.06>=tg[0])&(ti+h+0.06<=tg[-1]); ts=ti[sel]
    def wgt(t):
        Tm,Tp=body(t-h),body(t+h); return rotation_vectors(np.swapaxes(Tm[:,:3,:3],1,2)@Tp[:,:3,:3])/(2*h)
    wi=imu[sel,4:7]; fi=imu[sel,1:4]
    hp=lambda x:x-movmean(x,200)   # +-1 s
    res={}
    lags=np.arange(-0.04,0.0401,0.001); sc=[]
    W={}
    for d in lags: W[round(d,4)]=hp(wgt(ts+d))
    wih=hp(wi)
    for d in lags:
        wg=W[round(d,4)]; sc.append(((wih-wg)**2).sum())
    sc=np.array(sc); j=int(np.argmin(sc))
    # parabolic refine
    td=lags[j]
    if 0<j<len(lags)-1:
        a,b,c=sc[j-1],sc[j],sc[j+1]; td=lags[j]+0.001*0.5*(a-c)/(a-2*b+c)
    wg0=hp(wgt(ts))
    # E at td=0 and at best td
    def fitE(wg):
        X,*_=np.linalg.lstsq(wg,wih,rcond=None); return X.T-np.eye(3)   # wih ~ (I+E) wg
    E0=fitE(wg0); wg1=hp(wgt(ts+td)); E1=fitE(wg1)
    # scalar isotropic scale and per-axis
    rw=np.sqrt((wih**2).mean()); 
    # accel specific force
    T0=body(ts); Tm,Tp=body(ts-h),body(ts+h); a=(Tp[:,:3,3]-2*T0[:,:3,3]+Tm[:,:3,3])/h**2
    f=np.einsum('nji,nj->ni',T0[:,:3,:3],a+np.array([0,0,9.81])); fih=hp(fi); fh=hp(f)
    Xa,*_=np.linalg.lstsq(fh,fih,rcond=None); Ea=Xa.T-np.eye(3)
    # time offset of accel
    sa=[]
    for d in lags[::2]:
        T0=body(ts+d); Tm,Tp=body(ts+d-h),body(ts+d+h); a2=(Tp[:,:3,3]-2*T0[:,:3,3]+Tm[:,:3,3])/h**2
        f2=hp(np.einsum('nji,nj->ni',T0[:,:3,:3],a2+np.array([0,0,9.81]))); sa.append(((fih-f2)**2).sum())
    tda=lags[::2][int(np.argmin(sa))]
    return dict(f=e.name,td=td,E0=E0.tolist(),E1=E1.tolist(),Ea=Ea.tolist(),tda=tda,wrms=rw,res_w=float(np.sqrt(((wih-wg1@(np.eye(3)+E1).T)**2).mean())),rel_gain=float(sc[j]/sc[len(lags)//2]))
if __name__=='__main__':
    zs=sorted(glob.glob('/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61/*.zip'))
    if len(sys.argv)>2:
        c,n=int(sys.argv[1]),int(sys.argv[2]); json.dump([one(z) for z in zs[c::n]],open(f'a1_{c}.json','w')); sys.exit()
    R=sum([json.load(open(f'a1_{c}.json')) for c in range(4)],[])
    json.dump(R,open('a1.json','w'))
    td=np.array([r['td'] for r in R])*1e3; 
    for g in ('room','w13','rest26',None):
        idx=[i for i,r in enumerate(R) if g is None or group(r['f'])==g]; t=td[idx]
        E=np.array([R[i]['E1'] for i in idx]); Ea=np.array([R[i]['Ea'] for i in idx]); ta=np.array([R[i]['tda'] for i in idx])*1e3
        print(g,len(idx),'gyro td ms %.2f +- %.2f (sem), median %.2f; accel td ms %.2f +- %.2f'%(t.mean(),t.std()/np.sqrt(len(t)),np.median(t),ta.mean(),ta.std()/np.sqrt(len(ta))))
        print('  gyro E mean (x1e3):',np.round(E.mean(0)*1e3,2).tolist(),'sem',np.round(E.std(0)/np.sqrt(len(E))*1e3,2).tolist())
        print('  accel Ea mean (x1e3):',np.round(Ea.mean(0)*1e3,2).tolist(),'sem',np.round(Ea.std(0)/np.sqrt(len(E))*1e3,2).tolist())
