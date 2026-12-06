"""gtres.py EVALDIR POOL OUT.npz [offsets] : per-track GT-pose triangulation residual for TRK logs."""
import sys, glob, json, zipfile, os, numpy as np
sys.path.insert(0, '/dev/shm/sebastian-vio/viobench')
from viobench.tools.datasets.storage import read_episode
from viobench.tools.geometry import interpolate_poses, poses_to_matrices
EV, POOL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
OFFS = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [0]
def gtpose(z):
    e = read_episode(z, frames='none'); gt = e.ground_truth; tg = gt[:, 0]; ft = e.frame_times
    Tb = poses_to_matrices(interpolate_poses(tg, gt[:, 1:8], np.clip(ft, tg[0], tg[-1])))
    Tc = Tb @ np.asarray(e.T_body_camera)           # camera->world
    cam = json.loads(zipfile.ZipFile(z).read(os.path.basename(z)[:-4] + '/episode.json'))['config']['camera']
    return Tc, cam['fx'] / 2.0
def gtri(Tc, fxs, fr, xy):
    n = len(fr); R = Tc[fr, :3, :3]; p = Tc[fr, :3, 3]
    u = np.concatenate([xy, np.ones((n, 1))], 1); d = np.einsum('nij,nj->ni', R, u); d /= np.linalg.norm(d, axis=1, keepdims=True)
    M = np.eye(3)[None] - d[:, :, None] * d[:, None, :]
    A = M.sum(0); b = np.einsum('nij,nj->i', M, p)
    try: x = np.linalg.solve(A, b)
    except Exception: return np.nan, np.nan
    for _ in range(4):
        pc = np.einsum('nji,nj->ni', R, x[None] - p)
        if (pc[:, 2] < 0.05).any(): return np.nan, np.nan
        res = xy - pc[:, :2] / pc[:, 2:3]
        J = np.zeros((n, 2, 3)); iz = 1 / pc[:, 2]
        jp = np.zeros((n, 2, 3)); jp[:, 0, 0] = iz; jp[:, 1, 1] = iz; jp[:, 0, 2] = -pc[:, 0] * iz ** 2; jp[:, 1, 2] = -pc[:, 1] * iz ** 2
        J = np.einsum('nab,njb->naj', jp, R)
        H = np.einsum('naj,nak->jk', J, J) + 1e-9 * np.eye(3); g = np.einsum('naj,na->j', J, res)
        x = x + np.linalg.solve(H, g)
    pc = np.einsum('nji,nj->ni', R, x[None] - p); res = xy - pc[:, :2] / pc[:, 2:3]
    dof = max(2 * n - 3, 1)
    return float(np.sqrt((res ** 2).sum() / dof) * fxs), float(np.median(pc[:, 2]))
def one(args):
    ep, z = args
    Tc, fxs = gtpose(z); L = glob.glob(f'{EV}/{ep}/report/logs/*/stderr.txt')
    if not L: return ep, None
    rows = []
    for line in open(L[0]):
        if not line.startswith('TRK '): continue
        h, t = line.split('|'); h = h.split()[1:]; t = t.split(); n = int(h[1])
        fr = np.array([int(t[3 * k]) for k in range(n)]); xy = np.array([[float(t[3 * k + 1]), float(t[3 * k + 2])] for k in range(n)])
        rows.append((np.array([float(v) for v in h]), fr, xy))
    out = []
    for h, fr, xy in rows:
        r = [gtri(Tc, fxs, np.clip(fr + o, 0, len(Tc) - 1), xy)[0] for o in OFFS]
        out.append(list(h) + [fxs, fr[0], fr[-1]] + r)
    return ep, np.array(out)
if __name__ == '__main__':
    # usage: gtres.py EV POOL OUTDIR offsets EPISODE
    ep = sys.argv[5]; z = f'{POOL}/{ep}.zip'; r = one((ep, z))[1]
    if r is not None: np.save(f'{OUT}/{ep}.npy', r)
