"""run_dpvo_win.py FLIGHT : full DPVO (vo) logging, after each frame, the last W window keyframes (tstamp + w2c pose lietorch 7) -> dpvo_win/<F>.npy [N,W,8] (nan pad)."""
import sys, os, numpy as np, cv2, torch, json
torch.set_grad_enabled(False)
C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
sys.path.insert(0,C+'ext/dpvo')
from dpvo.config import cfg
from dpvo.dpvo import DPVO
f=sys.argv[1]; O=os.path.dirname(os.path.abspath(__file__))+'/dpvo_win/'
if os.path.exists(O+f+'.done'): sys.exit(0)
m=json.load(open(C+f'data/{f}/meta.json'))
cfg.merge_from_file(C+'ext/dpvo/config/default.yaml'); cfg.BUFFER_SIZE=1300
T=np.loadtxt(C+f'data/{f}/times.txt'); slam=None; W=24
intr=torch.tensor([m['fx'],m['fy'],m['cx'],m['cy']],dtype=torch.float).cuda()
out=np.full((len(T),W,8),np.nan,np.float32); init=np.zeros(len(T),np.int8)
for i,t in enumerate(T):
    g=cv2.imread(C+f'data/{f}/images/{i:04d}.png',0); im=torch.from_numpy(np.repeat(g[None],3,0)).cuda()
    if slam is None: slam=DPVO(cfg,C+'ext/weights/dpvo.pth',ht=480,wd=640,viz=False)
    slam(i,im,intr)
    if slam.is_initialized and slam.n>0:
        init[i]=1; n=slam.n; k=min(W,n)
        out[i,:k,0]=slam.pg.tstamps_[n-k:n].cpu().numpy() if hasattr(slam.pg.tstamps_,'cpu') else np.array(slam.pg.tstamps_[n-k:n])
        out[i,:k,1:]=slam.pg.poses_[n-k:n].cpu().numpy()
np.save(O+f+'.npy',out); np.save(O+f+'.init.npy',init); open(O+f+'.done','w').write('ok')
