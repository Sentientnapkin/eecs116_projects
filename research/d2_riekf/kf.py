"""1B.1 kf_consistency.py RUN [POOL=val90] : NEES (pos, vel, tilt, yaw, b_a, b_g, joint15) and NIS of msckf updates for a DIAG build run.
RUN = gen3/evals/d2_<RUN>/val90 ; GT biases estimated by LS from GT + IMU (4 s centred window; reference variance added to P).
Run with /home/rganapa/miniforge3/envs/lerobot/bin/python."""
import sys, glob, json, re, os
sys.path.insert(0,'/data/backups/rganapa/Sebastian/eecs116_projects/research/d2_riekf/../paradigm_diag/stage1b')
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import chi2
import gtlib
E = '/data/backups/rganapa/Sebastian/gen3/evals/'
SIG_A, SIG_G = 0.28, 0.07
def parse(path):
    ST, NIS = [], []
    for ln in open(path, errors='replace'):
        if ln.startswith('ST '):
            v = np.array(ln.split()[1:], float); ST.append(v)
        elif ln.startswith('NIS '):
            _, tag, k, m2, noise = ln.split(); NIS.append((int(k), float(m2), float(noise)))
    return np.array(ST), np.array(NIS)
def unpack_P(v):
    P = np.zeros((15, 15)); iu = np.triu_indices(15); P[iu] = v; return P + P.T - np.diag(np.diag(P))
def flight_nees(fid, ST, tol_t=0.0025):
    G = gtlib.load_episode(fid)
    tg, pg, Rg = G['tg'], G['pg'], G['Rg']
    ea, eg, ok = gtlib.bias_residuals(G)
    ba_t, ba_n = gtlib.smooth_bias(G['ti'], ea, ok, 4.0); bg_t, bg_n = gtlib.smooth_bias(G['ti'], eg, ok, 4.0)
    from scipy.spatial.transform import Slerp
    slerp = Slerp(tg, Rg)
    t0 = G['tc'][0]
    def gtp(t): return np.array([np.interp(t, tg, pg[:, i]) for i in range(3)])
    def gtv(t, h=0.01): return (gtp(t + h) - gtp(t - h)) / (2 * h)
    p0 = gtp(t0)
    # yaw offset psi from the first states (R_est ~ Rz(psi) R_gt)
    ps = []
    for s in ST[:3]:
        t = s[1] - tol_t; Rest = s[11:20].reshape(3, 3); M = Rest @ slerp(t).as_matrix().T; ps.append(np.arctan2(M[1, 0], M[0, 0]))
    psi = np.angle(np.mean(np.exp(1j * np.array(ps))))
    Rz = Rot.from_euler('z', psi)
    rows = []
    for s in ST:
        fr, t = int(s[0]), s[1] - tol_t
        if t >= tg[-3] or t <= tg[2]: continue
        Rest = s[11:20].reshape(3, 3); pos, vel, bg, ba = s[20:23], s[23:26], s[26:29], s[29:32]
        P = unpack_P(s[32:])
        Rtrue = (Rz * slerp(t)).as_matrix()
        th_b = Rot.from_matrix(Rest.T @ Rtrue).as_rotvec(); th_w = Rest @ th_b
        e_p = Rz.apply(gtp(t) - p0) - pos; e_v = Rz.apply(gtv(t)) - vel
        i4 = int(np.clip(np.searchsorted(G['ti'], t), 0, len(G['ti']) - 1))
        e_ba = ba_t[i4] - ba; e_bg = bg_t[i4] - bg
        rv_a = SIG_A**2 * ba_n[i4]; rv_g = SIG_G**2 * bg_n[i4]   # reference noise variance of the LS bias
        Pw = np.zeros((15, 15)); Rb = np.zeros((15, 15))
        Pm = P.copy(); Pm[0:3, :] = Rest @ P[0:3, :]; Pm[:, 0:3] = Pm[:, 0:3] @ Rest.T  # TH to world axes (cross terms rotated too)
        # blocks (world axes): tilt xy, yaw z
        def nees(e, S):
            S = 0.5 * (S + S.T)
            try: return float(e @ np.linalg.solve(S, e))
            except np.linalg.LinAlgError: return np.nan
        d = dict(fr=fr, t=t - t0)
        d['pos'] = nees(e_p, Pm[6:9, 6:9]); d['vel'] = nees(e_v, Pm[3:6, 3:6])
        d['tilt'] = nees(th_w[:2], Pm[0:2, 0:2]); d['yaw'] = nees(th_w[2:3], Pm[2:3, 2:3])
        d['ba'] = nees(e_ba, Pm[12:15, 12:15] + np.diag(rv_a)); d['bg'] = nees(e_bg, Pm[9:12, 9:12] + np.diag(rv_g))
        e15 = np.concatenate([th_w, e_v, e_p, e_bg, e_ba]); Pj = Pm.copy(); Pj[9:12, 9:12] += np.diag(rv_g); Pj[12:15, 12:15] += np.diag(rv_a)
        d['joint'] = nees(e15, Pj)
        # raw errors / predicted sigma for diagnostics
        d['e_pos'] = float(np.linalg.norm(e_p)); d['s_pos'] = float(np.sqrt(np.trace(Pm[6:9, 6:9])))
        d['e_vel'] = float(np.linalg.norm(e_v)); d['s_vel'] = float(np.sqrt(np.trace(Pm[3:6, 3:6])))
        d['e_tilt'] = float(np.linalg.norm(th_w[:2])); d['s_tilt'] = float(np.sqrt(np.trace(Pm[0:2, 0:2])))
        d['e_yaw'] = float(th_w[2]); d['s_yaw'] = float(np.sqrt(Pm[2, 2]))
        d['e_ba'] = float(np.linalg.norm(e_ba)); d['s_ba'] = float(np.sqrt(np.trace(Pm[12:15, 12:15])))
        d['e_bg'] = float(np.linalg.norm(e_bg)); d['s_bg'] = float(np.sqrt(np.trace(Pm[9:12, 9:12])))
        rows.append(d)
    return rows, dict(psi=float(psi))
DOF = dict(pos=3, vel=3, tilt=2, yaw=1, ba=3, bg=3, joint=15)
def main(run, pool='val90'):
    man = {r['id']: r for r in json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/val90_manifest.json'))['val']}
    fl = {}
    for p in glob.glob(E + f'd2_{run}/{pool}/*/*/report/logs/*/stderr.txt'):
        fid = p.split('/')[-5]; fl[fid] = p
    out = dict(rows=[], nis=[], per_flight={})
    for fid, p in sorted(fl.items()):
        ST, NIS = parse(p)
        if len(ST) < 5: continue
        rows, meta = flight_nees(fid, ST)
        env = man.get(fid, {}).get('environment', fid.split('-')[1])
        for r in rows: r['id'] = fid; r['env'] = env[:2]
        out['rows'] += rows
        if len(NIS): out['nis'] += [dict(id=fid, env=env[:2], k=int(a), m2=float(b), noise=float(c)) for a, b, c in NIS]
        out['per_flight'][fid] = meta
    json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + f'/kf_consistency_{run}.json', 'w'))
    return out
def report(out):
    rows = out['rows']; import collections
    bins = [(0, 3), (3, 10), (10, 30), (30, 61)]
    def agg(sel, name):
        s = f'{name:10s} n={len(sel):6d} '
        for k, dof in DOF.items():
            v = np.array([r[k] for r in sel if np.isfinite(r[k])])
            hi = chi2.ppf(0.975, dof) ; 
            s += f'| {k} {v.mean()/dof:5.2f} (med {np.median(v)/dof:4.2f}, >95%: {np.mean(v>chi2.ppf(0.95,dof))*100:3.0f}%) '
        print(s)
    print('NEES/dof (1.0 = consistent; mean, median, % above the 95% chi2 bound, expected 5%)')
    agg(rows, 'ALL')
    for e in ('ro', 'fo', 'wa'): agg([r for r in rows if r['env'] == e], 'env ' + e)
    for a, b in bins: agg([r for r in rows if a <= r['t'] < b], f't {a}-{b}s')
    print('error rms vs predicted sigma (rms over samples, all)')
    for k in ('pos', 'vel', 'tilt', 'yaw', 'ba', 'bg'):
        e = np.array([r['e_' + k] for r in rows]); s = np.array([r['s_' + k] for r in rows])
        print(f'  {k:5s} err rms {np.sqrt((e**2).mean()):.4f}  pred sigma rms {np.sqrt((s**2).mean()):.4f}  ratio {np.sqrt((e**2).mean()/(s**2).mean()):.2f}')
    nis = out['nis']
    if nis:
        k = np.array([n['k'] for n in nis]); m2 = np.array([n['m2'] for n in nis])
        print(f'NIS msckf batches: n={len(k)} mean m2/k (pooled) {m2.sum()/k.sum():.3f}; per-batch median m2/k {np.median(m2/k):.3f}; mean dof {k.mean():.1f}; '
              f'frac m2 > chi2 95% {np.mean(m2 > chi2.ppf(0.95, k))*100:.1f}%; frac < 5% quantile {np.mean(m2 < chi2.ppf(0.05, k))*100:.1f}%')
        for e in ('ro', 'fo', 'wa'):
            s = [n for n in nis if n['env'] == e]; kk = np.array([n['k'] for n in s]); mm = np.array([n['m2'] for n in s])
            print(f'   {e}: n={len(s)} pooled m2/k {mm.sum()/kk.sum():.3f}')
if __name__ == '__main__':
    out = main(sys.argv[1], *(sys.argv[2:3])); report(out)
