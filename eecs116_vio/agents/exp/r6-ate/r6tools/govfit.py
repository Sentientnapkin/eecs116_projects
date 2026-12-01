"""govfit.py DIR : least-squares fit of real step fuel on the governor's counters (PROF npz, PV ids from r5.c)."""
import glob, sys, numpy as np
rows = []
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); v = z['vals'].astype(float); t = z['tot'].astype(float)
    for i in range(1, len(t)):
        rows.append([t[i], v[i, 44], v[i, 45], v[i, 39], v[i, 16], v[i, 17], v[i, 18], v[i, 19], v[i, 38], v[i, 43]])
A = np.array(rows); y = A[:, 0]
names = ["klt", "rows", "nb", "cells", "units", "map", "prior", "vis"]
X = np.c_[np.ones(len(A)), A[:, 1:9]]
c, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ c
print("n", len(y), "fit r %.3f resid sd %.0fk" % (np.corrcoef(X @ c, y)[0, 1], res.std() / 1e3))
print("const %.0fk" % (c[0] / 1e3), " ".join(f"{n} {k/1e3:.1f}k" for n, k in zip(names, c[1:])))
print("counter means", " ".join(f"{n} {m:.1f}" for n, m in zip(names, A[:, 1:9].mean(0))))
print("rows pcts 50/90/99/max", np.percentile(A[:, 2], [50, 90, 99, 100]), "units pcts", np.percentile(A[:, 5], [50, 90, 100]), "cells", np.percentile(A[:, 4], [50, 90, 100]))
sat = A[:, 9] > 3400
print("on saturated frames: real 50/99/max %.2f/%.2f/%.2f M; pred max %.2f" % tuple(list(np.percentile(y[sat], [50, 99, 100]) / 1e6) + [(X @ c)[sat].max() / 1e6]))
