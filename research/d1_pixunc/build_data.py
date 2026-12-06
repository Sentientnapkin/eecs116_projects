"""build_data.py POOLDIR EVALDIR OUT.npz-dir : labels + features for every point observation that entered a triangulation (TR lines).
run with venv-teacher python.  label e_px = reprojection error (solution px, 320x240) of the KLT observation vs the point triangulated from GT poses."""
import sys,os,io,glob,json,zipfile,numpy as np,cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
from multiprocessing import Pool
cv2.setNumThreads(1)
PS=15
def tri(Rwc,pwc,uv):
    d=np.einsum('nij,nj->ni',Rwc,np.c_[uv,np.ones(len(uv))]);d/=np.linalg.norm(d,axis=1,keepdims=True)
    A=np.zeros((3,3));b=np.zeros(3)
    for k in range(len(uv)):
        M=np.eye(3)-np.outer(d[k],d[k]);A+=M;b+=M@pwc[k]
    if np.linalg.cond(A)>1e8:return None
    pf=np.linalg.solve(A,b)
    for _ in range(5):
        J=np.zeros((3,3));g=np.zeros(3)
        for k in range(len(uv)):
            pc=Rwc[k].T@(pf-pwc[k]);z=pc[2]
            if z<0.05:return None
            Jp=np.array([[1/z,0,-pc[0]/z**2],[0,1/z,-pc[1]/z**2]])@Rwc[k].T
            J+=Jp.T@Jp;g+=Jp.T@(uv[k]-pc[:2]/z)
        pf=pf+np.linalg.solve(J+1e-9*np.eye(3),g)
    return pf
def proj(Rwc,pwc,pf):
    pc=np.einsum('nji,nj->ni',Rwc,pf-pwc)
    return pc[:,:2]/pc[:,2:3],pc[:,2]
def gyro_rots(ti,gyro):
    dt=np.diff(ti);rv=gyro[:-1]*dt[:,None];Rs=Rot.from_rotvec(rv).as_matrix();Rc=np.zeros((len(ti),3,3));Rc[0]=np.eye(3)
    for i in range(len(rv)):Rc[i+1]=Rc[i]@Rs[i]
    return Rc  # body(i)->body(0)
def flight(a):
    zp,lg=a;fid=os.path.basename(zp)[:-4]
    z=zipfile.ZipFile(zp);ep=json.loads(z.read(f'{fid}/episode.json'))['config']
    def csv(n):return np.loadtxt(io.StringIO(z.read(f'{fid}/mav0/{n}/data.csv').decode()),delimiter=',',comments='#')
    gt=csv('state_groundtruth_estimate0');imu=csv('imu0');tc=np.genfromtxt(io.StringIO(z.read(f'{fid}/mav0/cam0/data.csv').decode()),delimiter=',',comments='#',usecols=0)*1e-9
    tg=gt[:,0]*1e-9;pg=gt[:,1:4];Rg=Rot.from_quat(gt[:,[5,6,7,4]]);slerp=Slerp(tg,Rg)
    ti=imu[:,0]*1e-9;gy=imu[:,1:4];Rb=gyro_rots(ti,gy)
    fxs=ep['camera']['fx']/2;cxs,cys=159.5,119.5
    T=np.array(ep['imu']['T_imu_cam']).reshape(4,4);Rbc=T[:3,:3];pbc=T[:3,3]
    clone_t={};recs=[]
    for ln in open(lg,errors='replace'):
        if ln.startswith('CL '):
            _,i,t=ln.split();clone_t[int(i)]=float(t)
        elif ln.startswith('TR '):
            f=ln.split()
            try:n=int(f[2]);v=np.array(f[3:],float).reshape(n,5)
            except Exception:continue
            if n<3 or any(int(c) not in clone_t for c in v[:,0]):continue
            recs.append(v)
    imgs={};
    def gray(ci):
        if ci not in imgs:
            nm=f'{fid}/mav0/cam0/data/{int(round(tc[ci]*1e9))}.png'
            im=cv2.imdecode(np.frombuffer(z.read(nm),np.uint8),-1);im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
            imgs[ci]=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        return imgs[ci]
    out=dict(pc=[],pa=[],f=[],e=[],kr=[],tid=[]);tid=0
    for v in recs:
        cid=v[:,0].astype(int);ts=np.array([clone_t[c] for c in cid]);n=len(v)
        if ts.min()<tg[1] or ts.max()>tg[-2] or ts.min()<tc[0]:continue
        if np.any(np.diff(ts)<=0):continue
        Rwb=slerp(ts).as_matrix();pwb=np.stack([np.interp(ts,tg,pg[:,i]) for i in range(3)],1)
        Rwc=Rwb@Rbc;pwc=pwb+np.einsum('nij,j->ni',Rwb,pbc);uv=v[:,1:3]
        keep=np.ones(n,bool);pf=None
        for it in range(2):
            if keep.sum()<3:pf=None;break
            pf=tri(Rwc[keep],pwc[keep],uv[keep])
            if pf is None:break
            pr,zz=proj(Rwc,pwc,np.tile(pf,(n,1)));e=np.linalg.norm(pr-uv,axis=1)*fxs
            if zz.min()<0.05:pf=None;break
            keep=e<4
        if pf is None:continue
        # derotated track positions in the anchor camera frame via integrated gyro
        ii=np.searchsorted(ti,ts).clip(1,len(ti)-1);Rbi=Rb[ii]            # body(t)->body(0)
        Ra=Rbi[0].T                                                         # body(0)->? use anchor as reference
        Rrel=np.einsum('ij,njk->nik',Ra,Rbi)                                 # body(t)->body(anchor)
        Rcr=np.einsum('ij,njk,kl->nil',Rbc.T,Rrel,Rbc)                       # cam(t)->cam(anchor)
        ray=np.c_[uv,np.ones(n)];dr=np.einsum('nij,nj->ni',Rcr,ray);dr=dr[:,:2]/dr[:,2:3]*fxs   # px, anchor frame
        ci=[int(np.argmin(abs(tc-t))) for t in ts]
        uvp=uv*fxs+np.array([cxs,cys])
        ga=gray(ci[0]);pa=cv2.getRectSubPix(ga,(PS,PS),tuple(map(float,uvp[0])))
        for k in range(n):
            g=gray(ci[k]);pcur=cv2.getRectSubPix(g,(PS,PS),tuple(map(float,uvp[k])))
            d1=dr[k]-dr[k-1] if k>=1 else np.zeros(2); d2=dr[k]-2*dr[k-1]+dr[k-2] if k>=2 else np.zeros(2)
            # leave-one-out neighbour prediction error (linear interp of k-1,k+1)
            lo=dr[k]-0.5*(dr[k-1]+dr[k+1]) if 0<k<n-1 else np.zeros(2)
            pd=pcur.astype(np.float32);sd=pd.std();gx=np.abs(np.diff(pd,axis=1)).mean();gyy=np.abs(np.diff(pd,axis=0)).mean()
            dist=np.hypot(uvp[k,0]-cxs,uvp[k,1]-cys)
            f=[k,n,ts[k]-ts[0],*d1,np.hypot(*d1),*d2,np.hypot(*d2),*lo,np.hypot(*lo),np.hypot(*(dr[k]-dr[0])),sd,pd.mean(),gx,gyy,dist,
               np.abs(pcur.astype(np.float32)-pa.astype(np.float32)).mean(),zz[k],np.linalg.norm(pf-pwc[k])]
            out['pc'].append(pcur);out['pa'].append(pa);out['f'].append(f);out['e'].append(e[k]);out['kr'].append(np.hypot(v[k,3],v[k,4]));out['tid'].append(tid)
        tid+=1
    return fid,{k:np.array(x) for k,x in out.items()},ep.get('setting_class',fid.split('-')[1])
if __name__=='__main__':
    pool,ev,od=sys.argv[1:4];os.makedirs(od,exist_ok=True)
    jobs=[]
    for zp in sorted(glob.glob(pool+'/*.zip')):
        fid=os.path.basename(zp)[:-4]
        if os.path.exists(f'{od}/{fid}.npz'):continue
        l=glob.glob(f'{ev}/*/*/{fid}/report/logs/*/stderr.txt')+glob.glob(f'{ev}/*/*/*/{fid}/report/logs/*/stderr.txt')+glob.glob(f'{ev}/*/*/*/*/report/logs/*/stderr.txt') if False else glob.glob(f'{ev}/**/{fid}/**/stderr.txt',recursive=True)
        if l:jobs.append((zp,l[0]))
    print(len(jobs),'flights',flush=True)
    sh,nsh=int(os.environ.get('SHARD',0)),int(os.environ.get('NSH',1))
    for j in jobs[sh::nsh]:
        fid,o,env=flight(j);np.savez(f'{od}/{fid}.npz',**o);print(fid,len(o['e']),flush=True)
