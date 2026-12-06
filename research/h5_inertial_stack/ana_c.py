"""Step0(c): rotor drag: low-passed IMU specific force x,y (body) vs GT body velocity; also accel scale check with smooth GT."""
import sys,glob,json,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench'); sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
from lib import group
def mm(x,k):
    cs=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x]),0); n=len(x); i=np.arange(n); lo=np.clip(i-k,0,n); hi=np.clip(i+k+1,0,n); return (cs[hi]-cs[lo])/(hi-lo)[:,None]
def one(z):
    e=read_episode(z,frames='none'); gt=e.ground_truth; tg=gt[:,0]; imu=e.imu; ti=imu[:,0]
    def body(t): return poses_to_matrices(interpolate_poses(tg,gt[:,1:8],np.clip(t,tg[0],tg[-1])))
    h=0.025; sel=(ti-h>=tg[0])&(ti+h<=tg[-1]); ts=ti[sel]
    T0,Tm,Tp=body(ts),body(ts-h),body(ts+h); Rg=T0[:,:3,:3]
    v=(Tp[:,:3,3]-Tm[:,:3,3])/(2*h); a=(Tp[:,:3,3]-2*T0[:,:3,3]+Tm[:,:3,3])/h**2
    vb=np.einsum('nji,nj->ni',Rg,v); fg=np.einsum('nji,nj->ni',Rg,a+np.array([0,0,9.81]))
    K=10; fi=mm(imu[sel,1:4],K); fgs=mm(fg,K); vbs=mm(vb,K)   # +-50 ms smoothing
    out=dict(f=e.name,vrms=float(np.sqrt((vb[:,:2]**2).mean())),frms=float(np.sqrt((fgs[:,:2]**2).mean())))
    # accel scale: fi vs fgs (smooth), per axis slope with intercept
    sl=[];
    for i in range(3):
        A=np.c_[fgs[:,i],np.ones(len(fgs))]; c,*_=np.linalg.lstsq(A,fi[:,i],rcond=None); sl.append(c[0])
    out['asl']=sl
    # drag: fgs_xy = -k v_xy + c  (GT specific force vs GT velocity) and IMU
    for nm,F in (('gt',fgs),('imu',fi)):
        ks=[]; r2=[]
        for i in range(2):
            A=np.c_[vbs[:,i],np.ones(len(vbs))]; c,*_=np.linalg.lstsq(A,F[:,i],rcond=None); res=F[:,i]-A@c; ks.append(-c[0]); r2.append(1-res.var()/F[:,i].var())
        out['k_'+nm]=ks; out['r2_'+nm]=r2
    # full 3x3 mixing of vb into fgs xy (body-frame linear drag matrix)
    A=np.c_[vbs,np.ones(len(vbs))]; c,*_=np.linalg.lstsq(A,fgs[:,:2],rcond=None); out['Dmat']=c[:3].T.tolist()
    return out
if __name__=='__main__':
    zs=sorted(glob.glob('/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61/*.zip'))
    if len(sys.argv)>2:
        c,n=int(sys.argv[1]),int(sys.argv[2]); json.dump([one(z) for z in zs[c::n]],open(f'c_{c}.json','w')); sys.exit()
    R=sum([json.load(open(f'c_{c}.json')) for c in range(4)],[]); json.dump(R,open('c.json','w'))
    for g in ('room','w13','rest26',None):
        S=[r for r in R if g is None or group(r['f'])==g]
        f=lambda k,i=None:np.array([r[k] if i is None else r[k][i] for r in S])
        print(g,len(S),'vrms %.2f frms(xy) %.2f'%(f('vrms').mean(),f('frms').mean()),'accel slopes imu~gt xyz',np.round(np.mean([r['asl'] for r in S],0),3).tolist())
        for nm in('gt','imu'):
            k=np.array([r['k_'+nm] for r in S]); r2=np.array([r['r2_'+nm] for r in S])
            print('  drag k(%s) x,y mean %s sem %s  R2 mean %s'%(nm,np.round(k.mean(0),3),np.round(k.std(0)/np.sqrt(len(k)),3),np.round(r2.mean(0),3)))
        print('  Dmat mean',np.round(np.mean([r['Dmat'] for r in S],0),3).tolist())
