"""simgate.py QDIR PROFDIR : simulate gating R5_PRE per frame from the measured per-frame fuel of r4 (f0), r5 = KC+PRE (f1)
and KC only (f2). For a pre-clone frame t (f1 > f2), PRE's cost is f1[t]-f2[t] and its saving lands on t+1. Gate inputs
from the r4 PROF run (nb = vals[:,39], rows = vals[:,45]). Prints the peak ratio per flight for each gate."""
import glob, os, sys, numpy as np
G = {'none': lambda t, P: False, 'all': lambda t, P: True, 'nb0': lambda t, P: P['nb'][t] == 0,
     'rows<10': lambda t, P: P['rows'][t] < 10, 'oracle': None}
res = {g: [] for g in G}
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    n = os.path.basename(f)[:-4]; z = np.load(f); f0, f1, f2 = z['f0'], z['f1'], z['f2']
    p = np.load(f"{sys.argv[2]}/{n}.npz"); P = {'nb': p['vals'][:, 39], 'rows': p['vals'][:, 45]}
    d = f1 - f2; pre = [t for t in range(len(f0) - 1) if d[t] > 5e3 and d[t + 1] < 0]
    for g, fn in G.items():
        s = f2.astype(float).copy()
        if g == 'oracle':  # greedy: apply PRE where it lowers max(f[t], f[t+1])
            for t in pre:
                if max(s[t] + d[t], s[t + 1] + d[t + 1]) < max(s[t], s[t + 1]): s[t] += d[t]; s[t + 1] += d[t + 1]
        else:
            for t in pre:
                if fn(t, P): s[t] += d[t]; s[t + 1] += d[t + 1]
        res[g].append((n, f0.max(), s.max()))
for g, r in res.items():
    a = np.array([x[2] / x[1] for x in r]); print(f"{g:8s} agg {max(x[2] for x in r)/max(x[1] for x in r):.4f} median {np.median(a):.4f} worst {a.max():.4f} " + ' '.join(f"{x[2]/x[1]:.3f}" for x in r))
