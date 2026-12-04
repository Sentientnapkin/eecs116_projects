"""Render GT optical-axis depth for 20 frames of a stored stage-3 flight (WSL, ~/.venv with hyperlux + conta).
    python render_gt.py ZIP OUTDIR
Same pose replay as the friend's gen3/research/i5/depth_smoke.py (rr.Flight, frames linspace(30, n-31, 20), sharp
render at the frame timestamp), but at the native image size so stored-frame features can be sampled exactly.
Saves OUTDIR/<id>.npz: gray (20,H,W) uint8 stored frames, depth (20,H,W) float32 (inf = invalid), K (native), ids."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rr import Flight, make_renderer
from hyperlux.camera import RGB, Depth
import conta, hyperlux

zp, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
f = Flight(zp)
name = f.ep['name']
scene = f.scene if f.scene.endswith('.glb') else conta.resolve(f.scene)
W, H = f.cfg['image']['width'], f.cfg['image']['height']
t = time.time()
sc = hyperlux.load_scene(scene, fidelity='high', preserve_instances=True)
ids = np.linspace(30, len(f.ft) - 31, 20, dtype=int)
r = make_renderer(W, H, 20, [RGB('float32'), Depth()]); r.init(sc)
r.set_cameras(np.stack([f.cam_row(r, f.ft[i]) for i in ids])); r.render(); r.synchronize()
o = {type(d).__name__: h for d, h in r.outputs.items()}
dep = o['Depth'].read().copy().astype(np.float32)
rgb = o['RGB'].read()[..., :3].copy()
gray = np.stack([f.frame(i) for i in ids])
# render/stored alignment check (NCC of gray render vs stored frame)
import cv2
rg = np.stack([cv2.cvtColor(np.clip(x * 255 + .5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for x in rgb])
nccs = []
for a, b in zip(rg, gray):
    a = a.astype(np.float32) - a.mean(); b = b.astype(np.float32) - b.mean()
    nccs.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9)))
valid = np.isfinite(dep) & (dep > 0)
np.savez_compressed(os.path.join(out, name + '.npz'), gray=gray, depth=dep, K=f.K, ids=ids, W=W, H=H,
                    fov=f.fov, ncc=np.array(nccs), rgb_gray=rg)
print(json.dumps(dict(id=name, scene=f.scene, W=W, H=H, fov=f.fov, valid=float(valid.mean()),
                      med_depth=float(np.median(dep[valid])), ncc_mean=float(np.mean(nccs)), secs=time.time() - t)), flush=True)
