"""orac.py K NPZDIR... : oracle 'perfect start': subtract the position error vector at t0 from every later frame (0 before)."""
import os, sys, glob, numpy as np
from viobench.tools.datasets.sources import episodes
K = int(sys.argv[1]); rows = []
for D in sys.argv[2:]:
    for f in sorted(glob.glob(D + "/*.npz")):
        n = os.path.basename(f)[:-4]; zp = os.path.expanduser(f"~/data/s3match/{n}.zip")
        if not os.path.exists(zp): continue
        e = np.load(f)[f"e{K}"]; g = next(iter(episodes([zp]))).ground_truth_state()
        d = e[:, :3] - g[:, :3]; r = [np.sqrt(np.mean(np.sum(d ** 2, 1)))]
        for i0 in (20, 45, 60, 100):
            dd = d.copy(); dd[i0:] -= d[i0]; dd[:i0] = 0; r.append(np.sqrt(np.mean(np.sum(dd ** 2, 1))))
        rows.append([n, np.linalg.norm(g[0, 7:10])] + r)
a = np.array([r[2:] for r in rows]); v0 = np.array([r[1] for r in rows])
print("n", len(rows), "ATE", a[:, 0].mean().round(4), "oracle perfect-until t0 = 1.0/2.25/3.0/5.0 s:", a[:, 1:].mean(0).round(4))
for m, s in ((v0 < 0.1, "hover"), (v0 >= 0.1, "moving")): print(s, m.sum(), a[m].mean(0).round(4))
