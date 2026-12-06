"""train.py NAME [--heads 1] [--gyro 1] [--freeze_base 0] [--steps N] [--lr] : fine-tune DPVO on VIOBench train flights (pose loss + head losses)."""
import sys,os,json,argparse,zipfile,time,threading,queue,random,numpy as np,cv2,torch
H='/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi/'; C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
sys.path.insert(0,H); 
from h1net import *
ap=argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--heads',type=int,default=1); ap.add_argument('--gyro',type=int,default=1)
ap.add_argument('--freeze_base',type=int,default=0); ap.add_argument('--steps',type=int,default=6000); ap.add_argument('--lr',type=float,default=2e-5)
ap.add_argument('--nf',type=int,default=15); ap.add_argument('--warm',type=int,default=1500); ap.add_argument('--strides',default='1,1,1,2'); ap.add_argument('--init',default=''); ap.add_argument('--hw',type=float,default=0.3); ap.add_argument('--threads',type=int,default=6)
a=ap.parse_args()
fl=json.load(open(H+'train_list.json')); random.seed(0)
D={}; 
def meta(n):
    if n not in D:
        z=np.load(H+f'data/{n}.npz'); zf=zipfile.ZipFile(str(z['zip']))
        rows=zf.read(f'{n}/mav0/cam0/data.csv').decode().strip().splitlines()[1:]
        D[n]=dict(gt=z['gt'],dR=z['dR'],K=z['K'],fns=[r.split(',')[1].strip() for r in rows],zip=str(z['zip']))
    return D[n]
def sample():
    while True:
        n=random.choice(fl); m=meta(n); st=random.choice([int(x) for x in a.strides.split(',')]); N=len(m['gt']); L=a.nf*st
        s=random.randint(0,N-L); idx=s+st*np.arange(a.nf); g=m['gt'][idx]
        span=np.linalg.norm(g[:,:3].max(0)-g[:,:3].min(0))
        if span<0.4*max(1,st/2): continue
        dR=[np.eye(3)]
        for k in range(1,a.nf):
            Q=np.eye(3)
            for j in range(idx[k-1]+1,idx[k]+1): Q=Q@m['dR'][j]
            dR.append(Q)
        zf=zipfile.ZipFile(m['zip']); ims=[]
        for i in idx:
            im=cv2.imdecode(np.frombuffer(zf.read(f'{n}/mav0/cam0/data/{m["fns"][i]}'),np.uint8),cv2.IMREAD_GRAYSCALE); ims.append(im)
        return np.stack(ims),g,np.stack(dR),m['K']
Q=queue.Queue(maxsize=8)
def work():
    while True: Q.put(sample())
for _ in range(a.threads): threading.Thread(target=work,daemon=True).start()
torch.cuda.set_per_process_memory_fraction(0.42)
net=H1Net(heads=bool(a.heads)); net.load_base(C+'ext/weights/dpvo.pth')
if a.init: print(net.load_state_dict(torch.load(a.init,map_location='cpu'),strict=False))
net.cuda().train()
if a.freeze_base:
    for n_,p_ in net.named_parameters():
        if not n_.startswith('head'): p_.requires_grad=False
params=[p for p in net.parameters() if p.requires_grad]; print('trainable',sum(p.numel() for p in params),flush=True)
opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=1e-6)
sch=torch.optim.lr_scheduler.OneCycleLR(opt,a.lr,a.steps,pct_start=0.02,cycle_momentum=False,anneal_strategy='linear')
log=open(H+f'logs/train_{a.name}.log','a'); t0=time.time(); os.makedirs(H+'ckpt',exist_ok=True)
for step in range(1,a.steps+1):
    ims,g,dR,K=Q.get()
    images=torch.from_numpy(ims).float().cuda()[None,:,None].repeat(1,1,3,1,1)
    poses=SE3(torch.from_numpy(g[None,:,:7]).float().cuda()).inv()
    intr=torch.from_numpy(K).float().cuda().view(1,1,4).repeat(1,a.nf,1)
    dRt=torch.from_numpy(dR).float()
    opt.zero_grad()
    try:
        mode='random' if (not a.heads or step<=a.warm) else 'train'
        o=net.forward_train(images,poses,intr,dRt if a.gyro else None,STEPS=14+2*0,mode=mode,use_gyro=bool(a.gyro),use_drop=step>a.warm,aux=bool(a.heads))
        lp,m=pose_loss(o['traj']); loss=lp*(0 if a.freeze_base else 1)
        if a.heads:
            ls,ldl,hm=head_loss(o); loss=loss+a.hw*(ls+ldl); m.update(hm)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params,10.0); opt.step(); sch.step()
    except Exception as ex:
        print('step fail',step,repr(ex)[:200],flush=True); opt.zero_grad(); continue
    m['loss']=float(loss); 
    if step%20==0: s=f'{step} {time.time()-t0:.0f}s '+' '.join(f'{k}={v:.4g}' for k,v in m.items()); print(s,flush=True); log.write(s+'\n'); log.flush()
    if step%1000==0 or step==a.steps: torch.save(net.state_dict(),H+f'ckpt/{a.name}.pth')
open(H+f'ckpt/{a.name}.done','w').write('ok')
