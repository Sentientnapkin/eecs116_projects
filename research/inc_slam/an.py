"""an.py NAME... : per-run w13 / rest26 mean ATE, final & rms yaw error (deg, about gravity), peak fuel; vs first NAME.
Trajectories from gen3/evals/inc_NAME/pool/inc_NAME-<sha>/<ep>/report/logs/*/estimate.tum, GT from the pool zips."""
import sys,json,glob,zipfile,os,numpy as np
def q2m(q):  # n x 4 (x,y,z,w)
    x,y,z,w=q.T;n=len(x);M=np.empty((n,3,3))
    M[:,0,0]=1-2*(y*y+z*z);M[:,0,1]=2*(x*y-z*w);M[:,0,2]=2*(x*z+y*w)
    M[:,1,0]=2*(x*y+z*w);M[:,1,1]=1-2*(x*x+z*z);M[:,1,2]=2*(y*z-x*w)
    M[:,2,0]=2*(x*z-y*w);M[:,2,1]=2*(y*z+x*w);M[:,2,2]=1-2*(x*x+y*y);return M
def rv(M):
    c=np.clip((np.trace(M,axis1=1,axis2=2)-1)/2,-1,1);a=np.arccos(c)
    v=np.stack([M[:,2,1]-M[:,1,2],M[:,0,2]-M[:,2,0],M[:,1,0]-M[:,0,1]],1)
    s=np.sin(a);k=np.where(s>1e-8,a/(2*np.maximum(s,1e-8)),0.5);return v*k[:,None]
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
ids=json.load(open(R+'p0b_forest_oracle/pool_ids.json'));w13=set(ids['worst13']);v90=set(ids['val90_forest'])-w13
Rbc=np.array([[0,0,1],[-1,0,0],[0,-1,0.]])  # camera->body (T_imu_cam rotation)
_gt={}
def gt(ep):
    if ep in _gt: return _gt[ep]
    z=zipfile.ZipFile(R+'p0b_forest_oracle/pool/%s.zip'%ep);n=[i for i in z.namelist() if 'groundtruth' in i and i.endswith('data.csv')][0]
    a=np.loadtxt(z.open(n),delimiter=',',comments='#');_gt[ep]=a;return a
def yaw(name,ep):
    d=glob.glob('/data/backups/rganapa/Sebastian/gen3/evals/inc_%s/pool/*/%s/report/logs/*/estimate.tum'%(name,ep))
    if not d: return None
    e=np.loadtxt(d[0]);g=gt(ep)
    tg=g[:,0]*1e-9
    idx=np.searchsorted(tg,e[:,0]-1e-6);idx=np.clip(idx,0,len(tg)-1)
    Rg=q2m(np.c_[g[idx,5:8],g[idx,4]])@Rbc   # world<-cam
    Re=q2m(e[:,4:8])                          # cam0<-camk
    Rg0=Rg[0]; Rrel=np.einsum('ji,njk->nik',Rg0,Rg)                 # cam0<-camk (gt)
    dR=np.einsum('nij,nkj->nik',Re,Rrel)                            # est * gt^-1 (cam0 frame)
    rvv=rv(dR); g0=Rg0.T@np.array([0,0,1.])
    y=np.degrees(rvv@g0); return y
def load(n):
    f=R+'inc_slam/res/%s.pool.json'%n
    return {r['id']:r for r in json.load(open(f))}
if __name__=='__main__':
    names=sys.argv[1:]
    print('%-22s %7s %7s %7s | %6s %6s | %6s %6s | peak'%('run','w13','rest26','all39','yawF13','yawR13','yawFr','yawRr'))
    for n in names:
        try: r=load(n)
        except Exception as ex: print(n,'missing');continue
        def m(s,k='ate'): v=[r[i][k] for i in s if i in r and r[i].get(k) is not None];return np.mean(v) if v else float('nan')
        yf={};
        for ep in r:
            y=yaw(n,ep)
            if y is not None: yf[ep]=(abs(y[-1]),np.sqrt(np.mean(y**2)))
        f=lambda s,j: np.mean([yf[i][j] for i in s if i in yf]) if any(i in yf for i in s) else float('nan')
        pk=max((x.get('peak') or 0) for x in r.values())
        print('%-22s %7.3f %7.3f %7.3f | %6.2f %6.2f | %6.2f %6.2f | %.2fM'%(n,m(w13),m(v90),m(w13|v90),f(w13,0),f(w13,1),f(v90,0),f(v90,1),pk/1e6))
