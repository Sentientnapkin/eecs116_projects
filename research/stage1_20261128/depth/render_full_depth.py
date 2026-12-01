"""Bounded full-flight depth-only export for one cached warehouse validation flight."""
import os,sys,time,json
from pathlib import Path
import numpy as np
sys.path.insert(0,'/data/backups/rganapa/Sebastian/gen3/research/i5')
from rr import Flight,make_renderer
from hyperlux.camera import Depth
import conta,hyperlux
zip_path=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
f=Flight(str(zip_path)); fid=f.ep['name']; W,H=320,240; B=64
scene=f.scene if f.scene.endswith('.glb') else conta.resolve(f.scene)
t0=time.time(); sc=hyperlux.load_scene(scene,fidelity='high',preserve_instances=True); scene_s=time.time()-t0
r=make_renderer(W,H,B,[Depth()]); r.init(sc); dh=next(iter(r.outputs.values()))
depth=np.empty((len(f.ft),H,W),np.float16); valid=np.empty((len(f.ft),H,W),np.bool_)
for a in range(0,len(f.ft),B):
 ids=np.arange(a,min(a+B,len(f.ft))); rows=[f.cam_row(r,f.ft[int(i)]) for i in ids]
 while len(rows)<B: rows.append(rows[-1])
 r.set_cameras(np.stack(rows)); r.render(); r.synchronize(); d=dh.read()[:len(ids)].copy()
 ok=np.isfinite(d)&(d>0); depth[a:a+len(ids)]=d.astype(np.float16); valid[a:a+len(ids)]=ok
 print(f'frames={a+len(ids)}/{len(f.ft)} valid={ok.mean():.6f}',flush=True)
sx=W/f.cfg['image']['width']; sy=H/f.cfg['image']['height']; K=np.array([[f.K[0,0]*sx,0,(f.K[0,2]+.5)*sx-.5],[0,f.K[1,1]*sy,(f.K[1,2]+.5)*sy-.5],[0,0,1]],dtype=np.float64)
poses=[]
for t in f.ft:
 R,p=f.cam_world(t); poses.append(np.vstack([np.column_stack([R,p]),[0,0,0,1]]))
poses=np.stack(poses)
path=out/f'{fid}_depth320.npz'; np.savez_compressed(path,depth=depth,valid=valid,K=K,T_wc=poses,timestamps=f.ft,frame_index=np.arange(len(f.ft),dtype=np.int32))
meta={'id':fid,'scene':f.scene,'source_zip':str(zip_path),'n_frames':len(f.ft),'shape':list(depth.shape),'dtype':str(depth.dtype),'valid_fraction':float(valid.mean()),'valid_fraction_min':float(valid.mean(axis=(1,2)).min()),'valid_fraction_max':float(valid.mean(axis=(1,2)).max()),'K':K.tolist(),'T_wc_shape':list(poses.shape),'timestamp_start':float(f.ft[0]),'timestamp_end':float(f.ft[-1]),'depth_units':'meters; optical-axis z; invalid=inf','timing':'sharp mid-exposure at episode camera timestamps','scene_load_s':scene_s,'render_and_save_s':time.time()-t0,'bytes':path.stat().st_size}
(out/f'{fid}_depth320.json').write_text(json.dumps(meta,indent=2)+'\n'); print(json.dumps(meta,indent=2),flush=True)
if path.stat().st_size>500_000_000: raise RuntimeError('compressed output exceeded 500 MB bound')
