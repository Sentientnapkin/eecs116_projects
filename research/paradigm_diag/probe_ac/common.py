import numpy as np, torch, glob, os
D='/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac/'
def qmul(a,b):
    w1,x1,y1,z1=a.unbind(-1); w2,x2,y2,z2=b.unbind(-1)
    return torch.stack([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2],-1)
def q2R(q):  # wxyz -> (...,3,3) body->world
    w,x,y,z=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(*q.shape[:-1],3,3)
def mahony(gyro,acc,dt=0.005,kp=1.0,ki=0.02,n0=40):
    """causal complementary (Mahony) tilt filter standing in for the filter attitude. gyro/acc (B,T,3) cuda. returns q wxyz (B,T,4) body->world (yaw drifts)."""
    B,T,_=gyro.shape; dev=gyro.device
    a0=acc[:,:n0].mean(1); up=a0/a0.norm(dim=1,keepdim=True)  # up in body frame
    # q rotating body->world with world up=(0,0,1): rotate body up -> z
    z=torch.tensor([0.,0.,1.],device=dev).expand(B,3)
    c=(up*z).sum(1); ax=torch.cross(up,z,dim=1); w=1+c
    q=torch.cat([w[:,None],ax],1); q=q/q.norm(dim=1,keepdim=True)
    bias=torch.zeros(B,3,device=dev); out=torch.empty(B,T,4,device=dev); zv=torch.tensor([0.,0.,1.],device=dev)
    for i in range(T):
        out[:,i]=q
        R=q2R(q); upb=R[:,2,:]            # world z axis expressed in body = R^T z = row 2 of R
        a=acc[:,i]; an=a/a.norm(dim=1,keepdim=True).clamp(min=1e-6)
        good=((a.norm(dim=1)-9.81).abs()<1.5).float()[:,None]
        e=torch.cross(an,upb,dim=1)*(0.2+0.8*good)  # body-frame correction axis
        bias=bias-ki*e*dt
        om=gyro[:,i]-bias+kp*e
        ang=om.norm(dim=1,keepdim=True)*dt; ax=om/om.norm(dim=1,keepdim=True).clamp(min=1e-9)
        dq=torch.cat([torch.cos(ang/2),ax*torch.sin(ang/2)],1)
        q=qmul(q,dq); q=q/q.norm(dim=1,keepdim=True)
    return out
def load_set(files,dev):
    """pad flights; returns dict of cuda tensors + lengths"""
    Z=[np.load(f) for f in files]; T=max(len(z['t']) for z in Z); B=len(Z)
    def pad(k,d):
        a=np.zeros((B,T,d),np.float64);
        for i,z in enumerate(Z): a[i,:len(z[k])]=z[k]
        return torch.tensor(a,dtype=torch.float64)
    L=torch.tensor([len(z['t']) for z in Z]); t=torch.zeros(B,T,dtype=torch.float64)
    for i,z in enumerate(Z): t[i,:len(z['t'])]=torch.tensor(z['t'])
    return dict(t=t,L=L,gyro=pad('gyro',3),acc=pad('acc',3),p=pad('p',3),q=pad('q',4),v=pad('v',3),ids=[os.path.basename(f)[:-4] for f in files])
