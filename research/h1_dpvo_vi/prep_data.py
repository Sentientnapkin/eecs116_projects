"""prep_data.py : per train flight -> data/<id>.npz (gt c2w rel-to-first [N,7] xyzw, gyro dR_cam [N,3,3] (cam i-1 -> i incr, dR[0]=I), K, imu) + train_list.json. Excludes pool61. Uses val749 + out/keep (v3 val/ v1 val) only."""
import sys,glob,os,json,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
def expm(v):
    th=np.linalg.norm(v,axis=1,keepdims=True); k=v/np.maximum(th,1e-12); K=np.zeros((len(v),3,3))
    K[:,0,1]=-k[:,2];K[:,0,2]=k[:,1];K[:,1,0]=k[:,2];K[:,1,2]=-k[:,0];K[:,2,0]=-k[:,1];K[:,2,1]=k[:,0]
    th=th[:,:,None]; return np.eye(3)[None]+np.sin(th)*K+(1-np.cos(th))*K@K
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'; H=R+'h1_dpvo_vi/'; os.makedirs(H+'data',exist_ok=True)
pool=set(json.load(open(R+'c0_ceiling/flights.json'))['room']+json.load(open(R+'c0_ceiling/flights.json'))['w13']+json.load(open(R+'c0_ceiling/flights.json'))['rest26'])
def zips():
    d={}
    for p in glob.glob('/data/backups/rganapa/Sebastian/gen3/pools/val749/*.zip')+glob.glob('/data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va*.zip'):
        n=os.path.basename(p)[:-4]
        if n not in pool and '-fo-' in n or '-wa-' in n or '-ro-' in n:
            if n not in pool: d[n]=os.path.realpath(p)
    return d
def one(a):
    n,z=a; o=H+f'data/{n}.npz'
    if os.path.exists(o): return n
    try:
        e=read_episode(z,frames='none'); g=np.asarray(e.ground_truth_relative()); ft=np.asarray(e.frame_times); imu=np.asarray(e.imu)
        Rbc=np.asarray(e.T_body_camera)[:3,:3]; cam=e.config['camera']
        t=imu[:,0]; w=imu[:,4:7]; N=len(ft); dR=np.tile(np.eye(3),(N,1,1))
        for i in range(1,N):
            m=(t>ft[i-1])&(t<=ft[i]); dt=np.diff(np.concatenate([[ft[i-1]],t[m]])); ww=w[m]
            Rb=expm(ww*dt[:,None]) if m.any() else np.eye(3)[None]
            Q=np.eye(3)
            for r in Rb: Q=Q@r
            dR[i]=Rbc.T@Q@Rbc
        np.savez(o,gt=g[:,:7].astype(np.float64),dR=dR,ft=ft,K=np.array([cam['fx'],cam['fy'],cam['cx'],cam['cy']]),imu=imu.astype(np.float64),Tbc=np.asarray(e.T_body_camera),zip=z)
        return n
    except Exception as ex: print('FAIL',n,ex); return None
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor as TP
    Z=zips(); print(len(Z),'candidate flights')
    with TP(16) as p: ok=[x for x in p.map(one,sorted(Z.items())) if x]
    json.dump(sorted(ok),open(H+'train_list.json','w')); print(len(ok))
