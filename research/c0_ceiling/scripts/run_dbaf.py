"""run_dbaf.py FLIGHT. DBA-Fusion mono VIO (all frames processed, no motion-filter skipping). Output out/dbaf/<F>/run_causal.txt (+raw result.txt)."""
import sys, os, json, math, argparse, numpy as np, cv2, torch
C='/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling/'
sys.path.insert(0,C+'ext/dbaf_lib'); sys.path.insert(0,C+'ext/dbafusion'); sys.path.insert(0,C+'ext/dbafusion/dbaf')
from dbaf import DBAFusion
import gtsam
f=sys.argv[1]; O=C+f'out/dbaf/{f}/'; os.makedirs(O,exist_ok=True)
D=C+f'data/{f}/'; m=json.load(open(D+'meta.json')); Tbc=np.array(m['T_body_cam'])
T=np.loadtxt(D+'times.txt'); N=len(T)
imu=np.loadtxt(D+'imu.csv',delimiter=','); imu[:,0]/=1e9; imu[:,1:4]*=180/math.pi
stamp_file=O+'stamps.csv'
with open(stamp_file,'w') as fo:
    for i,t in enumerate(T): fo.write(f"{int(round(t*1e9))},{i:04d}.png\n")
a=argparse.Namespace(weights=C+'ext/weights/droid.pth',buffer=80,image_size=[384,512],max_factors=48,beta=0.3,filter_thresh=0.0,warmup=8,
  keyframe_thresh=3.0,frontend_thresh=16.0,frontend_window=25,active_window=8,inac_range=3,frontend_radius=2,frontend_nms=1,backend_thresh=22.0,
  backend_radius=2,backend_nms=3,upsample=False,visual_only=0,far_threshold=0.02,translation_threshold=0.0,mask_threshold=-1,skip_edge=[],
  save_pkl=False,pklpath=O+'r.pkl',show_plot=False,resultpath=O+'result.txt',stereo=False,vi_warmup=12)
torch.multiprocessing.set_start_method('spawn')
clahe=cv2.createCLAHE(2.0,tileGridSize=(8,8)); dbaf=None
sc=0.8
for i,t in enumerate(T):
    g=cv2.imread(D+f'images/{i:04d}.png',0); g=cv2.resize(g,(512,384)); g=clahe.apply(g)
    image=torch.as_tensor(np.repeat(g[None],3,0))[None]
    intr=torch.as_tensor([m['fx']*sc,m['fy']*sc,m['cx']*sc,m['cy']*sc],dtype=torch.float)
    if dbaf is None:
        dbaf=DBAFusion(a)
        dbaf.frontend.all_imu=imu; dbaf.frontend.all_gnss=[]; dbaf.frontend.all_odo=[]
        dbaf.frontend.all_stamp=(T[:,None]).astype(np.float64)
        dbaf.video.Ti1c=Tbc; dbaf.video.Tbc=gtsam.Pose3(Tbc)
        dbaf.video.state.set_imu_params([0.04,0.01,0.01414,0.00849])
        dbaf.video.init_pose_sigma=np.array([0.1,0.1,0.0001,0.0001,0.0001,0.0001]); dbaf.video.init_bias_sigma=np.array([1.0]*6)
        dbaf.frontend.translation_threshold=0.0; dbaf.frontend.graph.mask_threshold=-1
    dbaf.track(float(t),image,intrinsics=intr)
try: dbaf.frontend.result_file.flush()
except Exception: pass
# convert causal stream
L={}
for line in open(O+'result.txt'):
    p=line.split()
    if len(p)<8: continue
    tt=float(p[0]); i=int(np.argmin(abs(T-tt)))
    if abs(T[i]-tt)<2e-3: L[i]=[float(x) for x in p[1:8]]   # last line for that frame = pose when frame processed
from scipy.spatial.transform import Rotation as R
with open(O+'run_causal.txt','w') as fo:
    for i in range(N):
        if i in L:
            x=L[i]; Tw=np.eye(4); Tw[:3,:3]=R.from_quat(x[3:7]).as_matrix(); Tw[:3,3]=x[:3]; Tc=Tw@Tbc
            q=R.from_matrix(Tc[:3,:3]).as_quat(); fo.write(f"{i} {T[i]:.9f} 2 1 0 {Tc[0,3]:.9f} {Tc[1,3]:.9f} {Tc[2,3]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n")
        else: fo.write(f"{i} {T[i]:.9f} 1 0 0 0 0 0 0 0 0 1\n")
open(O+'DONE','w').write('ok'); os._exit(0)
