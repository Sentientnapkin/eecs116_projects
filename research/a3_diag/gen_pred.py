"""gen_pred.py : python (training-pipeline) predictions for every frame b>=5 of every val90 flight, per arm -> tabs/ARM.bin (inj table).
 stage A: 5-phase gray128 caches (prep2 code) in cache5/ ; stage B: net(img,vec,imu) per (flight, phase, anchor) with a=b-5 frames.  arms: name=ckpt:cfg"""
import sys, os, json, struct
from pathlib import Path
import numpy as np
sys.path.insert(0, '/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/learned_c')
sys.path.insert(0, '/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj')
HERE = Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag')
POOL = Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj/pools/val90')
VN = '/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj/'
ARMS = {'a3': (VN + 'runs/s1/imuf3_best.pt', 'imuf3:imu=1;f3=1'), 'a2': (VN + 'runs/s1/base_best.pt', 'base:imu=0'), 'ft': (VN + 'runs/s2a/ft.pt', 'imuf3:imu=1;f3=1')}
names = sorted(p.stem for p in POOL.glob('*.zip'))
def stageA(w):  # w = 'k/K' shard (separate processes; /dev/shm is full so no multiprocessing)
    import prep2
    prep2.CACHE = HERE / 'cache5'; prep2.PHASES = (0, 1, 2, 3, 4)
    todo = [dict(name=n, dir=str(POOL.resolve()), role='val') for n in names if not (HERE / 'cache5' / f'{n}.npz').exists()]
    k, K = int(w.split('/')[0]), int(w.split('/')[1]); todo = todo[k::K]
    for r in todo: print(prep2.one(r), flush=True)
def stageB(arms):
    import torch, lvt
    from lvt import parse, make, add_gw, D, predict
    sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
    from viobench.tools.datasets.storage import read_episode
    nets = {}
    for a in arms:
        ck, cs = ARMS[a]; c = parse(cs)[0]; n = make(c).cuda(); sd = torch.load(ck, map_location='cuda'); n.load_state_dict(sd.get('model', sd) if isinstance(sd, dict) and 'model' in sd else sd); n.eval(); nets[a] = (n, c)
    keys = {}; tabs = {a: [] for a in arms}; hdr = {a: [] for a in arms}; off = {a: 0 for a in arms}
    for fi, nm in enumerate(names):
        e = read_episode(POOL / f'{nm}.zip', frames='none'); key = e.imu_window(0)[0, 1:4].astype(np.float64); N = len(e.frame_times)
        T = {a: np.full((N, 6), np.nan, np.float32) for a in arms}
        for p in range(5):
            Dd = add_gw(D([HERE / 'cache5' / f'{nm}.npz'], 'cuda', (p,))); st = Dd.starts(); ib = (p + 5 * (Dd.pos[st] + 1)).cpu().numpy()
            for a in arms:
                n, c = nets[a]; mu, lv, _ = predict([n], [c], Dd, st)[0]
                v = np.concatenate([mu.cpu().numpy(), lv.cpu().numpy()], 1); ok = ib < N; T[a][ib[ok]] = v[ok]
            del Dd
        for a in arms:
            hdr[a].append(struct.pack('<3di i', *key, N, off[a]) if False else struct.pack('<3dii', *key, N, off[a] // 1)); tabs[a].append(T[a].ravel()); off[a] += N * 6
        print(fi, nm, N, flush=True)
    for a in arms:
        with open(HERE / 'tabs' / f'{a}.bin', 'wb') as f:
            f.write(struct.pack('<i', len(names))); [f.write(h) for h in hdr[a]]; f.write(np.concatenate(tabs[a]).astype('<f4').tobytes())
if __name__ == '__main__':
    if sys.argv[1] == 'A': stageA(sys.argv[2])
    else: stageB(sys.argv[2].split(','))
