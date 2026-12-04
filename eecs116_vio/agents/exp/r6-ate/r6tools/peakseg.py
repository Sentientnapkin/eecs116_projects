"""peakseg.py DIR : per-phase self fuel, top-1% frames (excluding frame 0) vs saturated median frames; phases ranked by difference."""
import glob, sys, numpy as np
S, T, G, C = [], [], [], []
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); S.append(z['seg'][1:].astype(float)); T += list(z['tot'][1:].astype(float)); G += list(z['vals'][1:, 43]); C.append(z['cnt'][1:])
S = np.vstack(S); T = np.array(T); G = np.array(G); C = np.vstack(C)
top = T >= np.percentile(T, 99); mid = (G > 3400) & (T > np.percentile(T[G > 3400], 40)) & (T < np.percentile(T[G > 3400], 60))
d = S[top].mean(0) - S[mid].mean(0)
print("top n %d mean %.2fM, mid n %d mean %.2fM" % (top.sum(), T[top].mean() / 1e6, mid.sum(), T[mid].mean() / 1e6))
for i in np.argsort(-np.abs(d))[:14]:
    print(f"phase {i:3d}: top {S[top, i].mean()/1e3:7.0f}k  mid {S[mid, i].mean()/1e3:7.0f}k  diff {d[i]/1e3:+7.0f}k  calls top {C[top, i].mean():.1f} mid {C[mid, i].mean():.1f}")
