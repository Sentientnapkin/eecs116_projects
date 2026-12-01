"""govcorr.py DIR : r4 PROF data, frames right before a clone frame: actual step fuel vs the governor estimate gov_used
(vals[:,43], k); prints the linear fit and the frames with the highest fuel."""
import glob, os, sys, numpy as np
X, Y, N = [], [], []
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); t = z['tot'].astype(float); cl = z['cnt'][:, 27] > 0; g = z['vals'][:, 43].astype(float)
    pre = np.flatnonzero(cl[1:]) ; pre = pre[pre > 0]
    X += list(g[pre]); Y += list(t[pre]); N += [(os.path.basename(f)[:-4], i) for i in pre]
X, Y = np.array(X), np.array(Y)
a, b = np.polyfit(X, Y, 1); r = np.corrcoef(X, Y)[0, 1]
print(f"pre-clone frames {len(X)}: tot = {a:.0f} * gov_k + {b:.0f}, r {r:.3f}; resid sd {np.std(Y - (a*X+b))/1e3:.0f}k")
o = np.argsort(-Y)[:15]
for i in o: print(N[i], f"tot {Y[i]/1e6:.3f}M gov {X[i]:.0f}k")
for th in (1500, 1800, 2000, 2200, 2400):
    print(th, f"frac of pre frames with gov_k < {th}: {np.mean(X < th):.2f}; max tot among them {Y[X < th].max()/1e6:.3f}M")
