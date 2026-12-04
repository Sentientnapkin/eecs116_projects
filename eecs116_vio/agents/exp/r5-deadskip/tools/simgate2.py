"""simgate2.py QDIR PROFDIR : fit step fuel ~ guest-observable counters (r4 PROF PVs: klt calls 44, rows 45, detect cells 16,
scored candidates 42, nb 39) on all frames, then simulate the gate 'PRE only if est(t) < T'."""
import glob, os, sys, numpy as np
fl = sorted(glob.glob(sys.argv[1] + '/*.npz')); X, Y = [], []
D = []
for f in fl:
    n = os.path.basename(f)[:-4]; z = np.load(f); p = np.load(f"{sys.argv[2]}/{n}.npz"); v = p['vals'].astype(float)
    F = np.c_[v[:, 44], v[:, 45], v[:, 16], v[:, 42], v[:, 39], np.ones(len(v))]
    X.append(F); Y.append(z['f0'].astype(float)); D.append((n, z['f0'], z['f1'], z['f2'], F))
X, Y = np.concatenate(X), np.concatenate(Y)
c, *_ = np.linalg.lstsq(X, Y, rcond=None); e = Y - X @ c
print('coef klt/rows/cells/scored/nb/1:', ' '.join(f"{x:.0f}" for x in c), f"resid sd {e.std()/1e3:.0f}k, r {np.corrcoef(X @ c, Y)[0,1]:.3f}")
for T in (1.6e6, 1.8e6, 2.0e6, 2.2e6, 2.4e6, 9e9):
    r = []
    for n, f0, f1, f2, F in D:
        d = f1 - f2; s = f2.astype(float).copy(); est = F @ c
        for t in range(len(f0) - 1):
            if d[t] > 5e3 and d[t + 1] < 0 and est[t] < T: s[t] += d[t]; s[t + 1] += d[t + 1]
        r.append((f0.max(), s.max()))
    a = np.array([y / x for x, y in r]); print(f"T {T/1e6:.1f}M agg {max(y for x,y in r)/max(x for x,y in r):.4f} median {np.median(a):.4f} worst {a.max():.4f}")
