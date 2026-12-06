import numpy as np,zipfile,cv2
from common import *
fid='s3v3tr-ro-9301525'; d=np.load(f'prepd/{fid}.npz'); z=zipfile.ZipFile(f'train_zips/{fid}.zip')
names=sorted([n for n in z.namelist() if n.endswith('.png')],key=lambda s:int(s.split('/')[-1][:-4]))
R=d['R'];p=d['p'];kf=d['kf'];off=np.concatenate([[0],np.cumsum(d['cnt'])]);pts=d['pts']
fx,cx,cy=intr(320,240,d['fx0'],d['cx0'],d['cy0']); print(fx,cx,cy)
def img(i): return small(gray(z.read(names[i])),320,240).astype(np.float32)
for gap in (12,60,240):
  for k in (240,480,720):
    q=k+gap; i=list(kf).index(k); P=pts[off[i]:off[i+1]]; c=P[:,:2]*4; Z=P[:,2]
    X=np.stack([(c[:,0]-cx)/fx*Z,(c[:,1]-cy)/fx*Z,Z],1)
    Ik=img(k);Iq=img(q); out=[]
    for dt in ([0,0,0],[.05,0,0],[0,.05,0],[.1,0,0],[0,0,.1]):
        Rr=R[q].T@R[k]; tr=R[q].T@(p[k]-p[q])+np.array(dt)
        Y=X@Rr.T+tr; uv=np.stack([fx*Y[:,0]/Y[:,2]+cx,fx*Y[:,1]/Y[:,2]+cy],1)
        ok=(Y[:,2]>0.1)&(uv[:,0]>8)&(uv[:,0]<312)&(uv[:,1]>8)&(uv[:,1]<232)
        e=[]
        for (a,b),(a2,b2) in zip(c[ok],uv[ok]):
            pa=cv2.getRectSubPix(Ik,(9,9),(a,b)).ravel();pb=cv2.getRectSubPix(Iq,(9,9),(a2,b2)).ravel()
            pa=(pa-pa.mean())/(pa.std()+1);pb=(pb-pb.mean())/(pb.std()+1); e.append(np.abs(pa-pb).mean())
        out.append('%.3f'%np.median(e))
    print(gap,k,len(Z),out)
