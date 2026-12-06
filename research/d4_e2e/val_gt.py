# GT positions/orientations at anchors (phase0: frames 0,5,10..) for val90 flights
import json,numpy as np,sys
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import poses_to_matrices, interpolate_poses
R='/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/'
M=json.load(open(R+'val90_manifest.json'))['val']; out={}
for m in M:
    ep=read_episode(R+'val90_pool/'+m['id']+'.zip',frames='lazy'); gt=ep.ground_truth; t=ep.frame_times
    for p in (0,2):
        a=np.arange(p,ep.num_frames,5)
        T=poses_to_matrices(interpolate_poses(gt[:,0],gt[:,1:8],t[a]))
        out[m['id']+f'_p{p}']=T.astype(np.float64)
    out[m['id']+'_env']=np.array(m['environment'])
np.savez('val_gt.npz',**out); print(len(M))
