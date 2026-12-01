"""nan.py DIR : net velocity measurements (R7N lines) vs GT camera-axis velocity at frame K, per scene:
rms error of net mean / of filter prior at K, z-score rms (calibration), per-axis bias; periodic (fire 6) vs other."""
import sys, os, glob, numpy as np
from viobench.tools.datasets.sources import episodes
S = {}
for d in sorted(glob.glob(sys.argv[1] + "/*/")):
    n = os.path.basename(d[:-1]); fs = glob.glob(d + "*/logs/*/stderr.txt")
    if not fs: continue
    L = [l.split()[1:] for l in open(fs[0]) if l.startswith("R7N ")]
    if not L: continue
    x = np.array(L, float); g = next(iter(episodes([os.path.expanduser(f"~/data/s3match/{n}.zip")]))).ground_truth_state()[:, 7:10]
    k = x[:, 0].astype(int) - 1; ok = (k >= 0) & (k < len(g)); x = x[ok]; k = k[ok]
    gt = g[k]; en = x[:, 3:6] - gt; ef = x[:, 9:12] - gt; z = en / x[:, 6:9]
    sc = n.split("-")[1]; S.setdefault(sc, []).append((n, en, ef, z, x[:, 2], x[:, 12]))
for sc, v in S.items():
    en = np.vstack([a[1] for a in v]); ef = np.vstack([a[2] for a in v]); z = np.vstack([a[3] for a in v]); f6 = np.concatenate([a[4] for a in v]); dep = np.concatenate([a[5] for a in v])
    print(f"{sc}: {len(v)} flights {len(en)} meas | net err rms xyz {np.sqrt((en**2).mean(0)).round(3)} filter-prior err rms {np.sqrt((ef**2).mean(0)).round(3)} | z rms {np.sqrt((z**2).mean(0)).round(2)} | net bias {en.mean(0).round(3)} | depthEMA med {np.median(dep):.1f}")
    m = f6 == 1; print(f"    periodic n={m.sum()} net rms {np.sqrt((en[m]**2).mean(0)).round(3)} prior rms {np.sqrt((ef[m]**2).mean(0)).round(3)}; per-flight net bias rms {np.sqrt(np.mean([a[1].mean(0)**2 for a in v],0)).round(3)}")
print("per-flight mean errors: corr(net bias, filter bias) per axis, and filter bias rms")
for sc, v in S.items():
    bn = np.array([a[1].mean(0) for a in v]); bf = np.array([a[2].mean(0) for a in v])
    print(sc, "corr", [round(np.corrcoef(bn[:, i], bf[:, i])[0, 1], 2) for i in range(3)], "filter bias rms", np.sqrt((bf ** 2).mean(0)).round(3), "slope", [round(np.polyfit(bn[:, i], bf[:, i], 1)[0], 2) for i in range(3)])
    # autocorrelation of net error (lag 1 measurement ~ 10 frames)
    ac = [np.mean([np.corrcoef(a[1][:-1, i], a[1][1:, i])[0, 1] for a in v if len(a[1]) > 5]) for i in range(3)]
    print("   net err lag-1 autocorr", np.round(ac, 2))
