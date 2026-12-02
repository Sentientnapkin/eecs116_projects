import sys,glob,json,numpy as np
from research import wasm_eval as W
def gray(f):
    f=f.astype(np.float32).reshape(240,2,320,2,3).mean((1,3))
    return np.floor((77*f[...,0]+150*f[...,1]+29*f[...,2]+128)/256)
def cellfrac(g,th):
    gx=np.zeros_like(g);gy=np.zeros_like(g)
    gx[:,1:-1]=g[:,2:]-g[:,:-2];gy[1:-1]=g[2:]-g[:-2]
    def s3(a):
        o=np.zeros_like(a);o[1:-1,1:-1]=sum(a[1+dy:a.shape[0]-1+dy,1+dx:a.shape[1]-1+dx] for dy in(-1,0,1) for dx in(-1,0,1));return o
    a=s3(gx*gx);b=s3(gy*gy);c=s3(gx*gy)
    sc=0.5*(a+b)-np.sqrt(0.25*(a-b)**2+c*c)
    cw,ch=32,40
    cells=sc[:240,:320].reshape(6,40,10,32).max((1,3))
    return [float((cells>t).mean()) for t in th]
th=[1000,500,250,100]
out={}
for t in('hi','ctl'):
    for z in sorted(glob.glob(f'pool_{t}/*.zip')):
        e=W.read_episode(z,frames='all');ep=z.split('/')[-1][:-4]
        fr=[cellfrac(gray(e.frames[i]),th) for i in range(10,1190,60)]
        g=gray(e.frames[600])
        out[ep]=dict(t=t,frac=np.mean(fr,0).tolist(),gstd=float(g.std()),gmean=float(g.mean()),**{k:e.meta['flight'].get(k) for k in('exposure_s','gain')})
        print(ep[-7:],t,np.round(out[ep]['frac'],2),round(out[ep]['gstd'],1),flush=True)
json.dump(out,open('tex.json','w'))
