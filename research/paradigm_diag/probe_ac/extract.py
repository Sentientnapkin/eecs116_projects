"""extract.py SET : range-read only imu0/data.csv + groundtruth csv from each flight zip (stored, uncompressed; no images downloaded),
resample GT to IMU timestamps, save data/SET/ID.npz  (t, gyro, acc, p, q[wxyz], v_world). val90 read from local pool zips. Resumable."""
import sys, json, io, os, zipfile, urllib.request, urllib.error, numpy as np, concurrent.futures as cf
from urllib.parse import quote
H='/data/backups/rganapa/Sebastian/eecs116_projects/research/'
TOK=open('/data/backups/rganapa/Sebastian/hf/token').read().strip()
class NoRedir(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**k): return None
class RF(io.RawIOBase):
    def __init__(s,path):
        url='https://huggingface.co/datasets/SentientNapkin/viobench-stage3/resolve/main/'+quote(path)
        op=urllib.request.build_opener(NoRedir)
        try: op.open(urllib.request.Request(url,method='HEAD',headers={'Authorization':'Bearer '+TOK}),timeout=60)
        except urllib.error.HTTPError as e:
            s.url=e.headers['Location']; s.size=int(e.headers.get('x-linked-size') or 0)
        if not s.size:
            r=urllib.request.urlopen(urllib.request.Request(s.url,headers={'Range':'bytes=0-0'}),timeout=60); s.size=int(r.headers['Content-Range'].split('/')[1])
        s.pos=0; s.nbytes=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0):
        s.pos={0:o,1:s.pos+o,2:s.size+o}[w]; return s.pos
    def read(s,n=-1):
        if n<0: n=s.size-s.pos
        n=min(n,s.size-s.pos)
        if n<=0: return b''
        for a in range(4):
            try:
                r=urllib.request.urlopen(urllib.request.Request(s.url,headers={'Range':f'bytes={s.pos}-{s.pos+n-1}'}),timeout=120); b=r.read(); break
            except Exception as e:
                if a==3: raise
        s.pos+=len(b); s.nbytes+=len(b); return b
    def readinto(s,b):
        d=s.read(len(b)); b[:len(d)]=d; return len(d)
def qmul(a,b):
    w1,x1,y1,z1=a.T; w2,x2,y2,z2=b.T
    return np.stack([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2],1)
def one(row,split,out):
    fid=row['id']; fn=f'{out}/{fid}.npz'
    if os.path.exists(fn): return fid,'cached'
    if split=='val90': zf=zipfile.ZipFile(H+f'snace_residual_motion/dataset/val90_pool/{fid}.zip'); rf=None
    else: rf=RF(row['path']); zf=zipfile.ZipFile(rf)
    n=fid
    imu=np.loadtxt(io.StringIO(zf.read(f'{n}/mav0/imu0/data.csv').decode()),delimiter=',',comments='#')
    gt=np.loadtxt(io.StringIO(zf.read(f'{n}/mav0/state_groundtruth_estimate0/data.csv').decode()),delimiter=',',comments='#')
    t=imu[:,0]*1e-9; tg=gt[:,0]*1e-9
    ok=(t>=tg[0])&(t<=tg[-1]); t=t[ok]; imu=imu[ok]
    p=np.stack([np.interp(t,tg,gt[:,1+i]) for i in range(3)],1)
    qq=np.stack([np.interp(t,tg,gt[:,4+i]) for i in range(4)],1)
    # quaternion sign continuity before interp done on GT grid
    q0=gt[:,4:8].copy(); s=np.sign(np.sum(q0[1:]*q0[:-1],1)); s=np.concatenate([[1],np.cumprod(np.where(s==0,1,s))]); q0*=s[:,None]
    qq=np.stack([np.interp(t,tg,q0[:,i]) for i in range(4)],1); qq/=np.linalg.norm(qq,axis=1,keepdims=True)
    vg=np.gradient(gt[:,1:4],tg,axis=0)
    v=np.stack([np.interp(t,tg,vg[:,i]) for i in range(3)],1)
    np.savez(fn+'.tmp.npz',t=t,gyro=imu[:,1:4].astype(np.float32),acc=imu[:,4:7].astype(np.float32),p=p,q=qq,v=v,
             t_origin=np.float64(imu[0,0]*1e-9))
    os.replace(fn+'.tmp.npz',fn)
    return fid,(rf.nbytes if rf else 0)
if __name__=='__main__':
    split=sys.argv[1]; R=json.load(open('roster.json'))[split]; out=f'data/{split}'; os.makedirs(out,exist_ok=True)
    done=fail=0; tot=0
    with cf.ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 8) as ex:
        futs={ex.submit(one,r,split if split=='val90' else 'train',out):r['id'] for r in R}
        for f in cf.as_completed(futs):
            try:
                _,b=f.result(); done+=1; tot+=b if isinstance(b,int) else 0
            except Exception as e:
                fail+=1; print('FAIL',futs[f],repr(e)[:200],flush=True)
            if done%50==0: print(split,done,fail,tot/1e6,'MB',flush=True)
    print('DONE',split,done,fail,tot/1e6,'MB')
