"""Build per-flight tensors: production K5 displacement stream (rotated to ref by ESTIMATED attitude), IMU window integrals (gyro-propagated from the estimated anchor R), health feats, GT (labels/eval only)."""
import numpy as np,glob,os,torch,json,math
P='/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac/data/'
SD='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/health_v3/post_a2_shards_v3/'
G=torch.tensor([0.,9.81,0.],dtype=torch.float64)  # gravity in ref frame (y_ref = down, verified from stationary starts)
def expm(w):  # (...,3) -> (...,3,3)
    th=w.norm(dim=-1,keepdim=True).clamp(min=1e-12); k=w/th; K=torch.zeros(*w.shape[:-1],3,3,dtype=w.dtype)
    K[...,0,1]=-k[...,2];K[...,0,2]=k[...,1];K[...,1,0]=k[...,2];K[...,1,2]=-k[...,0];K[...,2,0]=-k[...,1];K[...,2,1]=k[...,0]
    th=th[...,None]; return torch.eye(3,dtype=w.dtype)+torch.sin(th)*K+(1-torch.cos(th))*K@K
def flight(f):
    fid=os.path.basename(f)[:-4]; sp='val90' if 'va-' in fid else 'train1500'
    z=np.load(f); d=np.load(P+f'{sp}/{fid}.npz'); t=d['t']; dt=0.005
    R=torch.tensor(z['R_anchor_to_ref'],dtype=torch.float64); N=len(R)
    i0=np.round((z['anchor_ns']/1e9-t[0])/dt).astype(int); assert i0.max()+50<len(t)
    idx=torch.tensor(i0[:,None]+np.arange(50)[None]); gy=torch.tensor(d['gyro'],dtype=torch.float64)[idx]; ac=torch.tensor(d['acc'],dtype=torch.float64)[idx]
    Rj=R.clone(); v=torch.zeros(N,3,dtype=torch.float64); p=torch.zeros_like(v); Rs=torch.zeros_like(R)
    for j in range(50):
        a=(Rj@ac[:,j,:,None])[...,0]+G; p=p+v*dt+0.5*a*dt*dt; v=v+a*dt; Rs=Rs+Rj; Rj=Rj@expm(gy[:,j]*dt)
    prod=torch.tensor(z['prior_body_m'][:,0],dtype=torch.float64); d_ref=(R@prod[...,None])[...,0]
    gd=torch.tensor(z['gt_delta_ref_m'],dtype=torch.float64); gp=torch.cat([torch.zeros(1,3,dtype=torch.float64),gd.cumsum(0)])
    gf=torch.tensor(z['global_features']*z['global_mask'],dtype=torch.float32)
    return fid,dict(d=d_ref.float(),R=R.float(),dv=v.float(),dp=p.float(),Rbar=(Rs/50).float(),gp=gp.float(),gf=gf,env=fid.split('-')[1])
for name,sp in (('train','train'),('val','val90')):
    fs=sorted(glob.glob(SD+sp+'/*.npz')); out={}
    for i,f in enumerate(fs):
        fid,r=flight(f); out[fid]=r
        if i%50==0: print(name,i,len(fs),flush=True)
    torch.save(out,f'data/{name}.pt')
