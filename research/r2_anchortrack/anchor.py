"""anchor.py: offline gate. Re-track each logged TR track vs its first observation (IC affine LK + FB check); compare residual vs GT-pose reprojection.
usage: SHARD=i NSH=n python anchor.py  -> out/shard_i.pkl   (venv-teacher python)"""
import sys,os,io,glob,json,zipfile,pickle,numpy as np,cv2
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc')
from scipy.spatial.transform import Rotation as Rot, Slerp
cv2.setNumThreads(1)
POOL='/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90'
EV='/data/backups/rganapa/Sebastian/gen3/evals/d1diag_val90'
R=int(os.environ.get('WR',7)); NIT=int(os.environ.get('NIT',8))
g=np.arange(-R,R+1,dtype=np.float32); GX,GY=np.meshgrid(g,g); X=GX.ravel(); Y=GY.ravel()
def tri(Rwc,pwc,uv):
    d=np.einsum('nij,nj->ni',Rwc,np.c_[uv,np.ones(len(uv))]);d/=np.linalg.norm(d,axis=1,keepdims=True)
    A=np.zeros((3,3));b=np.zeros(3)
    for k in range(len(uv)):
        M=np.eye(3)-np.outer(d[k],d[k]);A+=M;b+=M@pwc[k]
    if np.linalg.cond(A)>1e8:return None
    pf=np.linalg.solve(A,b)
    for _ in range(5):
        J=np.zeros((3,3));gg=np.zeros(3)
        for k in range(len(uv)):
            pc=Rwc[k].T@(pf-pwc[k]);z=pc[2]
            if z<0.05:return None
            Jp=np.array([[1/z,0,-pc[0]/z**2],[0,1/z,-pc[1]/z**2]])@Rwc[k].T
            J+=Jp.T@Jp;gg+=Jp.T@(uv[k]-pc[:2]/z)
        pf=pf+np.linalg.solve(J+1e-9*np.eye(3),gg)
    return pf
def proj(Rwc,pwc,pf):
    pc=np.einsum('nji,nj->ni',Rwc,pf-pwc);return pc[:,:2]/pc[:,2:3],pc[:,2]
def samp(I,W):
    px=W[0,0]*GX+W[0,1]*GY+W[0,2]; py=W[1,0]*GX+W[1,1]*GY+W[1,2]
    return cv2.remap(I,px.astype(np.float32),py.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).ravel()
def W0(c): return np.array([[1,0,c[0]],[0,1,c[1]],[0,0,1.]])
def mk_template(Ia,ca):
    A=W0(ca);T=samp(Ia,A)
    Tx=samp(Ia,W0(ca+[0.5,0]))-samp(Ia,W0(ca-[0.5,0]));Ty=samp(Ia,W0(ca+[0,0.5]))-samp(Ia,W0(ca-[0,0.5]))
    ts=T.std()+1e-3;return (T-T.mean())/ts,Tx/ts,Ty/ts
def lk(tpl,Ik,c0,affine=True,W=None):
    Tn,Tx,Ty=tpl
    SD=np.stack([Tx*X,Tx*Y,Ty*X,Ty*Y,Tx,Ty],1) if affine else np.stack([Tx,Ty],1)
    H=SD.T@SD
    Hs=H[-2:,-2:] if affine else H
    if np.linalg.eigvalsh(Hs)[0]<0.5*len(X)*0.25: return None
    Hi=np.linalg.inv(H+1e-6*np.eye(len(H)))
    W=W0(c0) if W is None else W.copy();err=1e9
    for it in range(NIT):
        w=samp(Ik,W);wn=(w-w.mean())/(w.std()+1e-3);e=wn-Tn;err=np.abs(e).mean()
        dp=Hi@(SD.T@e)
        if affine: Wd=np.array([[1+dp[0],dp[1],dp[4]],[dp[2],1+dp[3],dp[5]],[0,0,1.]])
        else: Wd=np.array([[1,0,dp[0]],[0,1,dp[1]],[0,0,1.]])
        W=W@np.linalg.inv(Wd)
        if np.hypot(dp[-2],dp[-1])<0.01:break
    return W,err
def flight(zp,lg):
    fid=os.path.basename(zp)[:-4]
    z=zipfile.ZipFile(zp);ep=json.loads(z.read(f'{fid}/episode.json'))['config']
    def csv(n):return np.loadtxt(io.StringIO(z.read(f'{fid}/mav0/{n}/data.csv').decode()),delimiter=',',comments='#')
    gt=csv('state_groundtruth_estimate0');tc=np.genfromtxt(io.StringIO(z.read(f'{fid}/mav0/cam0/data.csv').decode()),delimiter=',',comments='#',usecols=0)*1e-9
    tg=gt[:,0]*1e-9;pg=gt[:,1:4];slerp=Slerp(tg,Rot.from_quat(gt[:,[5,6,7,4]]))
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
            if n<4 or any(int(c) not in clone_t for c in v[:,0]):continue
            recs.append(v)
    imgs={}
    def gray(ci):
        if ci not in imgs:
            nm=f'{fid}/mav0/cam0/data/{int(round(tc[ci]*1e9))}.png'
            im=cv2.imdecode(np.frombuffer(z.read(nm),np.uint8),-1);im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
            imgs[ci]=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)
        return imgs[ci]
    rows=[]
    seen=set()
    for v in recs:
        cid=v[:,0].astype(int);key=(cid[0],round(v[0,1],4),round(v[0,2],4))
        if key in seen:continue
        seen.add(key)
        ts=np.array([clone_t[c] for c in cid]);n=len(v)
        if ts.min()<tg[1] or ts.max()>tg[-2] or ts.min()<tc[0] or np.any(np.diff(ts)<=0):continue
        Rwb=slerp(ts).as_matrix();pwb=np.stack([np.interp(ts,tg,pg[:,i]) for i in range(3)],1)
        Rwc=Rwb@Rbc;pwc=pwb+np.einsum('nij,j->ni',Rwb,pbc)
        uvc=v[:,1:3]*fxs+np.array([cxs,cys])  # chain, px
        ci=[int(np.argmin(abs(tc-t))) for t in ts]
        if len(set(ci))<n:continue
        Ia=gray(ci[0]);tpl=mk_template(Ia,uvc[0])
        V={'chain':uvc.copy(),'trans':uvc.copy(),'aff':uvc.copy()}
        ok={'chain':np.ones(n,bool),'trans':np.ones(n,bool),'aff':np.ones(n,bool)}
        fb=np.ones(n,bool);Wprev={'trans':None,'aff':None}
        for k in range(1,n):
            Ik=gray(ci[k])
            for nm,af in (('trans',False),('aff',True)):
                r=lk(tpl,Ik,uvc[k],affine=af)
                if r is None: ok[nm][k]=False;continue
                W,err=r;c=W[:2,2]
                if np.hypot(*(c-uvc[k]))>4 or err>0.6: ok[nm][k]=False
                V[nm][k]=c
                if nm=='aff':
                    # forward-backward: patch at c in frame k -> track back to anchor frame from chain anchor pos
                    tb=mk_template(Ik,c);rb=lk(tb,Ia,uvc[0],affine=False)
                    if rb is None or np.hypot(*(rb[0][:2,2]-uvc[0]))>0.5: fb[k]=False
        rows.append(dict(fid=fid,cid=cid,ts=ts,Rwc=Rwc,pwc=pwc,V=V,ok=ok,fb=fb,env=ep.get('setting_class',fid.split('-')[1])))
    for r in rows:r['fxs']=fxs;r['cxy']=(cxs,cys)
    return rows
if __name__=='__main__':
    sh,nsh=int(os.environ.get('SHARD',0)),int(os.environ.get('NSH',1));os.makedirs('out',exist_ok=True)
    jobs=[]
    for zp in sorted(glob.glob(POOL+'/*.zip')):
        fid=os.path.basename(zp)[:-4];l=glob.glob(f'{EV}/**/{fid}/**/stderr.txt',recursive=True)
        if l:jobs.append((zp,l[0]))
    lim=int(os.environ.get('LIM',0))
    for zp,lg in jobs[sh::nsh]:
        o=f'out/{os.path.basename(zp)[:-4]}.pkl'
        if os.path.exists(o):continue
        rows=flight(zp,lg);pickle.dump(rows,open(o,'wb'));print(o,len(rows),flush=True)
        if lim:break
