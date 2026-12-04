"""govsat.py DIR : PROF npz (r5p_prof): how often the governor saturates and real fuel vs gov_used at saturation."""
import glob, sys, numpy as np
G, T, R, NB = [], [], [], []
for f in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    z = np.load(f); T += list(z['tot'].astype(float)); v = z['vals']; G += list(v[:, 43].astype(float)); R += list(v[:, 45]); NB += list(v[:, 39])
G, T, R = np.array(G), np.array(T), np.array(R)
print("frames", len(G), "gov_used k pcts 50/90/99/max", np.percentile(G, [50, 90, 99, 100]).round())
sat = G > 3400
print("frac gov>3.4M", sat.mean().round(3), "real fuel on sat frames pcts 50/90/max", (np.percentile(T[sat], [50, 90, 100]) / 1e6).round(3) if sat.any() else None)
print("real fuel overall pcts 50/99/max", (np.percentile(T, [50, 99, 100]) / 1e6).round(3))
o = np.argsort(-T)[:10]; print("top frames: real M, gov k, rows", [(round(T[i] / 1e6, 3), int(G[i]), int(R[i])) for i in o])
a, b = np.polyfit(G, T, 1); print("fit real = %.2f*gov + %.0f, r %.3f" % (a / 1000, b, np.corrcoef(G, T)[0, 1]))
