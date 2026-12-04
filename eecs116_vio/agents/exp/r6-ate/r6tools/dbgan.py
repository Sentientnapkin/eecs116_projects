"""dbgan.py RUNDIR [RUNDIR2] : R6_DBG builds: per-frame fuel (logs/*/fuel.npy) vs governor counters (stderr R6 lines).
Columns: step gov_k klt rows nb cells units map netpend nclones fsc."""
import glob, sys, numpy as np
def load(d):
    F, X = [], []
    for ld in sorted(glob.glob(d + "/r_*/*/logs/*/")):
        f = np.load(ld + "fuel.npy").astype(float)
        L = [l.split()[1:] for l in open(ld + "stderr.txt") if l.startswith("R6 ")]
        x = np.array(L, float); n = min(len(x), len(f) - 1)
        F.append(f[1:1 + n]); X.append(x[:n]); 
    return np.concatenate(F), np.vstack(X)
names = "step gov klt rows nb cells units map netpend ncl fsc".split()
for d in sys.argv[1:]:
    f, x = load(d)
    print(d.split("/")[-1], "frames", len(f), "fuel p50/p99/max %.2f/%.2f/%.2f M" % tuple(np.percentile(f, [50, 99, 100]) / 1e6))
    top = f >= np.percentile(f, 99.5)
    for nm, i in [(n, k) for k, n in enumerate(names) if k > 0]:
        print(f"   {nm:7s} all {x[:, i].mean():8.1f}  top0.5% {x[top, i].mean():8.1f}")
    X = np.c_[np.ones(len(f)), x[:, 2:9]]; c, *_ = np.linalg.lstsq(X, f, rcond=None)
    print("   fit const %.0fk " % (c[0] / 1e3) + " ".join(f"{n} {v/1e3:.1f}k" for n, v in zip(names[2:9], c[1:])), "r %.3f" % np.corrcoef(X @ c, f)[0, 1])
    for p in (1, 0):
        m = x[:, 7] == p; print(f"   netpend={p}: frac {m.mean():.2f} fuel p50/p99/max %.2f/%.2f/%.2f" % tuple(np.percentile(f[m], [50, 99, 100]) / 1e6))
    m = x[:, 10] == 0; print("   clone frames (fsc 0): p50/p99/max %.2f/%.2f/%.2f" % tuple(np.percentile(f[m], [50, 99, 100]) / 1e6), "others %.2f/%.2f/%.2f" % tuple(np.percentile(f[~m], [50, 99, 100]) / 1e6))
