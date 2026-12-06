"""1B.2 klt_resid.py RUN : empirical KLT reprojection error (px) of point features entering MSCKF batches, triangulated with GT poses (DIAG=2 run).
   run with /home/rganapa/miniforge3/envs/lerobot/bin/python"""
import sys, glob, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, gtlib
from scipy.spatial.transform import Slerp
E = '/data/backups/rganapa/Sebastian/gen3/evals/'
def tri(Rwc, pwc, uv):
    # uv: (n,2) normalized coords; midpoint then GN
    d = np.einsum('nij,nj->ni', Rwc, np.c_[uv, np.ones(len(uv))]); d /= np.linalg.norm(d, axis=1, keepdims=True)
    A = np.zeros((3, 3)); b = np.zeros(3)
    for k in range(len(uv)):
        M = np.eye(3) - np.outer(d[k], d[k]); A += M; b += M @ pwc[k]
    if np.linalg.cond(A) > 1e8: return None
    pf = np.linalg.solve(A, b)
    for _ in range(5):
        J = np.zeros((3, 3)); g = np.zeros(3)
        for k in range(len(uv)):
            pc = Rwc[k].T @ (pf - pwc[k]); z = pc[2]
            if z < 0.05: return None
            Jp = np.array([[1 / z, 0, -pc[0] / z**2], [0, 1 / z, -pc[1] / z**2]]) @ Rwc[k].T
            r = uv[k] - pc[:2] / z; J += Jp.T @ Jp; g += Jp.T @ r
        pf = pf + np.linalg.solve(J + 1e-9 * np.eye(3), g)
    res = []
    for k in range(len(uv)):
        pc = Rwc[k].T @ (pf - pwc[k])
        if pc[2] < 0.05: return None
        res.append(uv[k] - pc[:2] / pc[2])
    return np.array(res), pf
def flight(fid, path):
    G = gtlib.load_episode(fid); ep = G['ep']['config']; fx = ep['camera']['fx']
    Timu = np.array(ep['imu']['T_imu_cam']).reshape(4, 4); Rbc = Timu[:3, :3]; pbc = Timu[:3, 3]
    slerp = Slerp(G['tg'], G['Rg'])
    clone_t = {}; out = []
    cnt = {0: 0, 1: 0, 2: 0}
    for ln in open(path, errors='replace'):
        if ln.startswith('CL '):
            _, i, t = ln.split(); clone_t[int(i)] = float(t)
        elif ln.startswith('OB '):
            f = ln.split(); fr, edge, n = int(f[1]), int(f[2]), int(f[3]); cnt[edge] = cnt.get(edge, 0) + 1
            if edge != 0 or n < 3: continue
            v = np.array(f[4:], float).reshape(n, 3); ids = v[:, 0].astype(int)
            if any(i not in clone_t for i in ids): continue
            ts = np.array([clone_t[i] for i in ids])
            if ts.min() < G['tg'][1] or ts.max() > G['tg'][-2]: continue
            Rwb = slerp(ts).as_matrix(); pwb = np.stack([np.interp(ts, G['tg'], G['pg'][:, i]) for i in range(3)], 1)
            Rwc = Rwb @ Rbc; pwc = pwb + np.einsum('nij,j->ni', Rwb, pbc)
            r = tri(Rwc, pwc, v[:, 1:3])
            if r is None: continue
            res, pf = r
            depth = np.linalg.norm(pf - pwc[-1])
            out.append(np.c_[res * fx, np.full(n, n), np.arange(n), np.full(n, depth)])
    return (np.concatenate(out) if out else np.zeros((0, 5))), cnt
if __name__ == '__main__':
    run = sys.argv[1]; allr = {}; cnts = {}
    for p in sorted(glob.glob(E + f'pd1b_{run}/*/*/*/report/logs/*/stderr.txt')):
        fid = p.split('/')[-5]; env = fid.split('-')[1]
        r, c = flight(fid, p); allr.setdefault(env, []).append(r); cnts[fid] = c; print(fid, len(r), c, flush=True)
    res = {}
    print('KLT reprojection residual (px per coordinate), GT-pose triangulation; rms corrected by sqrt(2n/(2n-3)) per feature')
    for env, L in list(allr.items()) + [('all', [x for l in allr.values() for x in l])]:
        r = np.concatenate(L); n = r[:, 2]; corr = np.sqrt(2 * n / (2 * n - 3))
        e = (r[:, :2] * corr[:, None]).ravel()
        mad = 1.4826 * np.median(np.abs(e - np.median(e)))
        q = np.percentile(np.abs(e), [50, 90, 99, 99.9])
        kurt = ((e - e.mean()) ** 4).mean() / e.var() ** 2
        print(f'{env}: n_obs={len(r)}  std {e.std():.3f}  MAD-sigma {mad:.3f}  |e| quantiles 50/90/99/99.9% {q.round(3)}  kurtosis {kurt:.1f}  frac>3*0.6px {np.mean(np.abs(e)>1.8)*100:.2f}%  frac>2px {np.mean(np.abs(e)>2)*100:.2f}%')
        res[env] = dict(std=float(e.std()), mad=float(mad), q=q.tolist(), kurt=float(kurt), n=int(len(r)))
    json.dump(res, open(os.path.dirname(os.path.abspath(__file__)) + f'/klt_resid_{run}.json', 'w'))
