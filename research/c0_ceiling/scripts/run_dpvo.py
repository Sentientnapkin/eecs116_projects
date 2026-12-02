"""run_dpvo.py FLIGHT MODE(vo|slam). Writes out/dpvo_<mode>/<FLIGHT>/run_causal.txt, run_final.txt, DONE."""
import sys, os, numpy as np, cv2, torch
torch.set_grad_enabled(False)
C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
sys.path.insert(0,C+'ext/dpvo')
from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.lietorch import SE3
f,mode=sys.argv[1],sys.argv[2]
O=C+f'out/dpvo_{mode}/{f}/'; os.makedirs(O,exist_ok=True)
if os.path.exists(O+'DONE'): sys.exit(0)
import json
m=json.load(open(C+f'data/{f}/meta.json'))
cfg.merge_from_file(C+'ext/dpvo/config/default.yaml'); cfg.BUFFER_SIZE=1300
if mode=='slam': cfg.merge_from_list(['LOOP_CLOSURE','True'])
T=np.loadtxt(C+f'data/{f}/times.txt'); slam=None
intr=torch.tensor([m['fx'],m['fy'],m['cx'],m['cy']],dtype=torch.float).cuda()
log=open(O+'run_causal.txt','w')
for i,t in enumerate(T):
    g=cv2.imread(C+f'data/{f}/images/{i:04d}.png',0); im=torch.from_numpy(np.repeat(g[None],3,0)).cuda()
    if slam is None: slam=DPVO(cfg,'/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/ext/weights/dpvo.pth',ht=480,wd=640,viz=False)
    slam(i,im,intr)
    if slam.is_initialized and slam.n>0:
        P=SE3(slam.pg.poses_[slam.n-1]).inv().data.cpu().numpy(); ok=1
        log.write(f"{i} {t:.9f} 2 1 0 "+" ".join(f"{x:.9f}" for x in P[:7])+"\n")
    else:
        log.write(f"{i} {t:.9f} 1 0 0 0 0 0 0 0 0 1\n")
log.close()
poses,ts=slam.terminate()
with open(O+'run_final.txt','w') as fo:
    for i,(p,t) in enumerate(zip(poses,T)):
        fo.write(f"{t:.6f} "+" ".join(f"{x:.9f}" for x in p[:7])+" 0\n")
open(O+'DONE','w').write('ok')
