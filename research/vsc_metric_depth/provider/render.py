#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/gen3/research/i5')
from rr import Flight,make_renderer
import conta,hyperlux
from hyperlux.camera import Depth
f=Flight(sys.argv[1]);n=int(sys.argv[3]);scene=f.scene if f.scene.endswith('.glb') else conta.resolve(f.scene)
if not Path(scene).is_file(): raise FileNotFoundError(scene)
r=make_renderer(128,96,16,[Depth()]);r.init(hyperlux.load_scene(scene,fidelity='high',preserve_instances=True));out=np.zeros((n,96,128),np.float32)
for j in range(0,n,16):
 count=min(16,n-j);ids=list(range(j,j+count));ids += [ids[-1]]*(16-count);rows=np.stack([f.cam_row(r,f.ft[i]) for i in ids]);d=rows[0];focal=128/np.linalg.norm(d[6:9])*np.linalg.norm(d[3:6]+d[6:9]/2+d[9:12]/2); expected=f.K[0,0]*0.2
 if not np.isclose(focal,expected,rtol=2e-5,atol=2e-4):raise ValueError('renderer intrinsics mismatch')
 r.set_cameras(rows);r.render();r.synchronize();out[j:j+count]=next(iter(r.outputs.values())).read().reshape(16,96,128)[:count];print('render',j+count,n,flush=True)
out[~np.isfinite(out)|(out<=0)]=0
np.save(sys.argv[2],out)
