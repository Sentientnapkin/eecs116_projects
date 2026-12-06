"""1B.2 empirical_qr.py imu : empirical IMU white noise + bias random-walk from GT vs IMU over val90 (pooled).
   run with /home/rganapa/miniforge3/envs/lerobot/bin/python"""
import sys, glob, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, gtlib
ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(gtlib.POOL + '*.zip'))
Ts = [1, 2, 4, 8, 16]
acc = {k: {T: [] for T in Ts} for k in ('a', 'g')}; wn = {'a': [], 'g': []}; b0 = {'a': [], 'g': []}; drift = {'a': [], 'g': []}
for fid in ids:
    E = gtlib.load_episode(fid); ea, eg, ok = gtlib.bias_residuals(E)
    ok = ok & (E['ti'] > 0.3)   # skip the startup transient where finite-difference GT is fine but be safe
    for key, e in (('a', ea), ('g', eg)):
        e = e[ok]
        # white noise: high-pass std (diff-based, robust to bias): std of first difference / sqrt2
        wn[key].append((np.diff(e, axis=0).std(0) / np.sqrt(2)))
        b0[key].append(e[:400].mean(0)); drift[key].append(e[-400:].mean(0) - e[:400].mean(0))
        for T in Ts:
            n = int(T / 0.005); m = len(e) // n
            if m < 3: continue
            mm = e[:m * n].reshape(m, n, 3).mean(1)
            d = np.diff(mm, axis=0)   # adjacent window-mean differences
            acc[key][T].append((d ** 2).mean(0))
out = {}
for key, sig in (('a', 0.28), ('g', 0.07)):
    w = np.mean(wn[key], 0)
    print(f'{key}: empirical white-noise std per axis {w} (config {sig});  initial |bias| mean {np.abs(np.array(b0[key])).mean():.4f} max {np.abs(np.array(b0[key])).max():.4f}')
    # var(diff of adjacent window means) = 2 s^2 /N + (2/3) q^2 T
    qs = []
    for T in Ts:
        v = np.mean(acc[key][T], 0).mean(); N = T / 0.005
        rest = v - 2 * w.mean() ** 2 / N
        q = np.sqrt(max(rest, 0) * 1.5 / T)
        qs.append(q); print(f'   T={T:2d}s windowdiff var {v:.3e} (noise part {2*w.mean()**2/N:.2e}) -> q = {q:.5f} /sqrt(s)')
    out[key] = dict(white=w.tolist(), q=qs)
print('filter assumption: ACCEL_BIAS_WALK 0.001, GYRO_BIAS_WALK 0.0006 per sqrt(s); config per-sample 0.001/0.0006 => per sqrt(s) = x sqrt(200): 0.01414 / 0.00849')
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/empirical_imu.json', 'w'))
