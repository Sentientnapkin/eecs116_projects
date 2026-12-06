import sys,json,glob,numpy as np
sys.path.insert(0,'/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from concurrent.futures import ProcessPoolExecutor
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/'
def quat(q):  # xyzw -> R
    x,y,z,w=q.T; n=np.sqrt(x*x+y*y+z*z+w*w); x,y,z,w=x/n,y/n,z/n,w/n
    R=np.empty((len(x),3,3))
    R[:,0,0]=1-2*(y*y+z*z);R[:,0,1]=2*(x*y-z*w);R[:,0,2]=2*(x*z+y*w)
    R[:,1,0]=2*(x*y+z*w);R[:,1,1]=1-2*(x*x+z*z);R[:,1,2]=2*(y*z-x*w)
    R[:,2,0]=2*(x*z-y*w);R[:,2,1]=2*(y*z+x*w);R[:,2,2]=1-2*(x*x+y*y)
    return R
def umey(s,t,scale=False,trans=True):
    ms,mt=(s.mean(0),t.mean(0)) if trans else (0*s[0],0*t[0])
    a=s-ms;b=t-mt;C=b.T@a/len(a);U,S,Vt=np.linalg.svd(C)
    Sg=np.eye(3);Sg[2,2]=np.sign(np.linalg.det(U@Vt));R=U@Sg@Vt
    c=(S*np.diag(Sg)).sum()/ (a**2).sum()*len(a) if scale else 1.0
    tt=mt-c*R@ms
    return c*(R@s.T).T+tt, c
def rms(e):return float(np.sqrt(np.mean(np.sum(e**2,1))))
def one(fid):
    ep=read_episode(D+'val90_pool/%s.zip'%fid)
    g=ep.ground_truth_state(); T=ep.frame_times
    f=glob.glob(D+'runs/val90_prod/%s/*/*/report/logs/*/estimate.tum'%fid)[0]
    est=np.loadtxt(f)
    est=est[:len(g)]
    pe=est[:,1:4]; pg=g[:,:3]
    cw=ep.camera_poses_world(); Rw=quat(cw[:1,3:7])[0]
    # world axes: z up assumed
    e_c=pe-pg; e_w=e_c@Rw.T
    # yaw-only (rotation about world z through origin), in world coordinates
    pe_w=pe@Rw.T; pg_w=pg@Rw.T
    def yawfit(trans):
        s=pe_w.copy();t=pg_w.copy()
        ms=s.mean(0) if trans else np.zeros(3); mt=t.mean(0) if trans else np.zeros(3)
        a=(s-ms)[:,:2];b=(t-mt)[:,:2]
        th=np.arctan2((a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum(),(a*b).sum())
        c,s_=np.cos(th),np.sin(th);R=np.array([[c,-s_,0],[s_,c,0],[0,0,1]])
        out=(R@(pe_w-ms).T).T+mt
        return out-pg_w, th
    ey,thy=yawfit(False); eyt,thyt=yawfit(True)
    se3,_=umey(pe,pg);sim3,sc=umey(pe,pg,True)
    out=dict(id=fid,env=fid[7:9],n=len(g),ate=rms(e_c),yaw=rms(ey),yawT=rms(eyt),se3=rms(se3-pg),sim3=rms(sim3-pg),scale=sc,
             yaw_deg=float(np.degrees(thy)))
    out['horiz']=float(np.sqrt(np.mean(np.sum(e_w[:,:2]**2,1))));out['vert']=float(np.sqrt(np.mean(e_w[:,2]**2)))
    out['vert_share']=float((e_w[:,2]**2).sum()/(e_w**2).sum())
    k=T<T[0]+3.0-1e-9; k3=int(k.sum())
    se=(e_c**2).sum(1)
    out['share_first3']=float(se[:k3].sum()/se.sum())
    out['ate_t_gt3_raw']=float(np.sqrt(se[k3:].mean()))
    off=e_c[k3-1];e2=e_c[k3:]-off
    out['ate_t_gt3_offset_removed']=rms(e2)
    out['err_at_3s']=float(np.linalg.norm(off))
    out['rms_first3']=float(np.sqrt(se[:k3].mean()))
    out['final_err']=float(np.linalg.norm(e_c[-1]))
    out['path']=float(np.linalg.norm(np.diff(pg,axis=0),axis=1).sum())
    # per-time-bins RMS
    nb=6;idx=np.array_split(np.arange(len(se)),nb);out['bin_rms']=[float(np.sqrt(se[i].mean())) for i in idx]
    # orientation error in world
    Re=quat(est[:,4:7+1]);Rg=quat(g[:,3:7])
    Dw=(Rw@Re)@np.swapaxes(Rw@Rg,1,2)
    yawe=np.degrees(np.arctan2(Dw[:,1,0]-Dw[:,0,1],Dw[:,0,0]+Dw[:,1,1]))
    tilt=np.degrees(np.arccos(np.clip(Dw[:,2,2],-1,1)))
    i3=k3-1
    out.update(yaw_err_3s=float(yawe[i3]),yaw_err_end=float(yawe[-1]),tilt_3s=float(tilt[i3]),tilt_end=float(tilt[-1]),tilt_mean=float(tilt.mean()),yaw_abs_mean=float(np.abs(yawe).mean()))
    # gravity check: GT z-range & world z of camera
    out['gt_z_range']=float(np.ptp((pg@Rw.T)[:,2]))
    out['gt_xy_range']=float(np.ptp((pg@Rw.T)[:,:2],0).max())
    return out
if __name__=='__main__':
    m=json.load(open(D+'val90_manifest.json'))['val']
    ids=[v['id'] for v in m]
    res=[one(i) for i in ids]
    json.dump(res,open('/data/backups/rganapa/Sebastian/eecs116_projects/research/forensics/d1.json','w'))
    import collections
    for env in ['fo','ro','wa','ALL']:
        r=[x for x in res if env=='ALL' or x['env']==env]
        print(env,len(r),{k:round(float(np.mean([x[k] for x in r])),3) for k in r[0] if k not in('id','env','bin_rms')})
