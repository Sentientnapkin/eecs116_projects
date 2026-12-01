"""a2_audit.py run|analyze.
run: evaluate builds a2log (OR=1 A2LOG=1) and a2off (same + LV_PERIOD=0) on val90, keeping eval dirs (stderr A2L lines, fuel.npy).
analyze: A2 velocity RMSE vs GT (body frame, at frame K) binned by env / speed / gyro / apply-delay; fuel; writes a2_profile.json."""
import sys, os, glob, json, re, subprocess, numpy as np
from pathlib import Path
W = Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1'); G = Path('/data/backups/rganapa/Sebastian/gen3')
PY = '/data/backups/rganapa/Sebastian/venv-teacher/bin/python'
POOL = '/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90'
M = {r['id']: r['environment'] for r in json.load(open('/data/backups/rganapa/Sebastian/eecs116_projects/research/snace_residual_motion/dataset/val90_manifest.json'))['val']}
B = {'a2log': 'OR=1 A2LOG=1', 'a2off': 'OR=1 A2LOG=1 LV_PERIOD=0'}
def run():
    for n, fl in B.items():
        if not (W / 'builds' / n / 'solution.wasm').exists():
            subprocess.run(['python3', str(W / 'mk3.py'), n, fl, str(W / 'src_or.c')], check=True)
        if not list((G / 'evals' / ('p1_' + n)).glob('val90/*/*/report/report.json')) :
            subprocess.run([PY, '-B', 'evalpool.py', 'p1_' + n, str(W / 'builds' / n / 'solution.wasm'), POOL, '8'], cwd=G, check=True, stdout=open(W / 'logs' / (n + '.log'), 'w'))
def load(n):
    out = {}
    for fp in glob.glob(str(G / 'evals' / ('p1_' + n) / 'val90/*/*/report/logs/*/fuel.npy')):
        d = Path(fp).parent; fid = Path(fp).parents[3].name
        txt = (d / 'stderr.txt').read_text(errors='ignore') if (d / 'stderr.txt').exists() else ''
        A = [list(map(float, l.split()[1:])) for l in txt.splitlines() if l.startswith('A2L ')]
        out[fid] = dict(fuel=np.load(fp).ravel(), a2=np.array(A).reshape(-1, 13))
    return out
def rmse(e): return float(np.sqrt(np.mean(e ** 2))) if len(e) else None
def analyze():
    L, O = load('a2log'), load('a2off')
    rows = []
    for fid, d in L.items():
        for a in d['a2']:
            kK, ka, nanch = a[0], a[1], a[2]; gt = a[3:6]; mu = a[6:9]; sd = a[9:12]; gy = a[12]
            rows.append([fid, M.get(fid, '?'), kK, ka - kK, nanch > 0, *gt, *mu, *sd, gy])
    env = np.array([r[1] for r in rows]); dly = np.array([r[3] for r in rows]); per = np.array([r[4] for r in rows])
    gt = np.array([r[5:8] for r in rows]); mu = np.array([r[8:11] for r in rows]); sd = np.array([r[11:14] for r in rows]); gy = np.array([r[14] for r in rows])
    spd = np.linalg.norm(gt, axis=1); err = mu - gt; e3 = np.linalg.norm(err, axis=1)
    z = err / sd
    def stats(m):
        return dict(n=int(m.sum()), rmse_3d=rmse(e3[m]), rmse_axis=[rmse(err[m, i]) for i in range(3)], mean_err=[float(err[m, i].mean()) if m.sum() else None for i in range(3)],
                    z_rms=rmse(z[m]) if m.sum() else None, mean_sd=float(sd[m].mean()) if m.sum() else None, rmse_over_speed=(rmse(e3[m]) / max(float(spd[m].mean()), 1e-6)) if m.sum() else None, mean_speed=float(spd[m].mean()) if m.sum() else None)
    P = dict(all=stats(np.ones(len(rows), bool)), periodic=stats(per), startup=stats(~per))
    P['by_env'] = {e: stats((env == e)) for e in sorted(set(env))}
    for nm, v, edges in (('by_speed', spd, [0, .5, 1, 1.5, 2, 3, 10]), ('by_gyro', gy, [0, .1, .3, .6, 1, 2, 20]), ('by_apply_delay_frames', dly, [-1, 0.5, 1.5, 2.5, 3.5, 5.5, 100])):
        P[nm] = {'%g-%g' % (edges[i], edges[i + 1]): stats((v >= edges[i]) & (v < edges[i + 1])) for i in range(len(edges) - 1)}
    P['by_env_speed'] = {e + '/' + k: stats((env == e) & (spd >= lo) & (spd < hi)) for e in sorted(set(env)) for k, lo, hi in (('slow<1', 0, 1), ('mid1-2', 1, 2), ('fast>2', 2, 99))}
    # speed-only baselines: RMSE of predicting velocity 0, and of predicting |v| exact direction-free
    P['ref_zero_predictor_rmse'] = rmse(np.linalg.norm(gt, axis=1))
    # fuel
    fr, fo = [], []; ph_r = np.zeros(10); ph_o = np.zeros(10); cnt = np.zeros(10)
    for fid in L:
        if fid not in O: continue
        a, b = L[fid]['fuel'], O[fid]['fuel']; n = min(len(a), len(b))
        fr.append((a.sum(), n, a.max())); fo.append((b.sum(), n, b.max()))
        for p in range(10): ph_r[p] += a[:n][p::10].sum(); ph_o[p] += b[:n][p::10].sum(); cnt[p] += len(a[:n][p::10])
    ncyc = [len(L[f]['a2']) for f in L]
    sn_cost = [193000, 50000, 108000, 108000, 77000, 77000, 178000, 83000, 140000]
    P['fuel'] = dict(sn_costtab_sum=sum(sn_cost), gray_each=234300, standalone_per_cycle_model=sum(sn_cost) + 2 * 234300, cycles_per_run_mean=float(np.mean(ncyc)),
                     standalone_per_run_model=float(np.mean(ncyc)) * (sum(sn_cost) + 2 * 234300),
                     inf_filter_total_per_run_with_A2=float(np.mean([x[0] for x in fr])), inf_filter_total_per_run_startup_net_only=float(np.mean([x[0] for x in fo])),
                     inf_filter_delta_per_run=float(np.mean([x[0] - y[0] for x, y in zip(fr, fo)])),
                     mean_frames=float(np.mean([x[1] for x in fr])), mean_per_frame_with=float(sum(x[0] for x in fr) / sum(x[1] for x in fr)), mean_per_frame_off=float(sum(x[0] for x in fo) / sum(x[1] for x in fo)),
                     peak_with=float(max(x[2] for x in fr)), peak_off=float(max(x[2] for x in fo)),
                     per_frame_delta_by_phase_mod10=list((ph_r - ph_o) / cnt),
                     note='a2off keeps the startup net (LC_START_EN=1, first apply) and drops the periodic re-anchors (LV_PERIOD=0); delta = periodic A2 only')
    P['model'] = dict(name='SN A2_kd (smallnet), generated wasm-SIMD q16 convs', input='64x48 gray: frame0 + derotated frame K (K=5 frames = 0.25 s at 20 Hz), mask, u, v coord channels (5 ch, u/v folded to bias map) + 19-d vector (accel/gyro means, dv/IMU, rel. rotation, fx)',
                      layers='conv3x3 s2: 5->8 ->16 ->24 ->32 (64x48 -> 4x3... head on 12x32=384 + 32-d vec embedding) -> FC 416->128 -> 6 (mu_body_vel(3), logvar(3))', params=66678,
                      params_note='W0 288 B0 8 W1 1152 B1 16 W2 3456 B2 24 W3 6912 B3 32 FW 608 FB0 32 H1W 53248 H1B 128 H2W 768 H2B 6; + 6144 constant bias map', micro_steps=9, period_frames=10, LV_PSCALE=1.35, LC_K=5)
    json.dump(P, open(W / 'a2_profile.json', 'w'), indent=1)
    print(json.dumps({k: P[k] for k in ('all', 'periodic', 'startup', 'ref_zero_predictor_rmse')}, indent=0)[:1500]); print(json.dumps(P['fuel'], indent=0))
if __name__ == '__main__': run() if sys.argv[1] == 'run' else analyze()
