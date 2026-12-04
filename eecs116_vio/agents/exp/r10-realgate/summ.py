"""summ.py DIR BASE TAG... : per tag over the episodes BASE also has: mean ATE, paired change vs BASE (mean of per-episode
differences, a 95% bootstrap CI, wins), median ATE, peak fuel and the worst per-episode peak-fuel ratio vs BASE."""
import glob, os, sys
import numpy as np


def load(d, tag):
    out = {}
    for f in glob.glob(os.path.join(d, tag, "*.npz")):
        z = np.load(f)
        out[os.path.basename(f)[:-4]] = (float(z["ate"]), float(z["fuel"].max()), z, float(np.degrees(z["rot"])) if "rot" in z else np.nan)
    return out


d, base = sys.argv[1], sys.argv[2]
B = load(d, base)
rng = np.random.default_rng(0)
print(f"{'tag':10s} {'n':>3s} {'meanATE':>8s} {'median':>7s} {'d vs base':>10s} {'95% CI':>17s} {'wins':>6s} {'peak':>9s} {'worst fuel x':>12s} same  rotRMSE(deg) mean/max")
for tag in sys.argv[3:]:
    C = load(d, tag)
    ks = sorted(k for k in C if k in B)
    if not ks:
        continue
    a = np.array([C[k][0] for k in ks]); b = np.array([B[k][0] for k in ks])
    diff = a - b
    bs = [diff[rng.integers(0, len(ks), len(ks))].mean() for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    fr = max(C[k][1] / B[k][1] for k in ks)
    same = sum(C[k][2]["est"].tobytes() == B[k][2]["est"].tobytes() for k in ks)
    print(f"{tag:10s} {len(ks):3d} {a.mean():8.4f} {np.median(a):7.4f} {100*diff.mean()/b.mean():+9.1f}% [{100*lo/b.mean():+6.1f},{100*hi/b.mean():+6.1f}]% "
          f"{(diff<0).sum():3d}/{len(ks):<2d} {max(C[k][1] for k in ks):9.0f} {fr:12.3f} {same:4d}  {np.mean([C[k][3] for k in ks]):5.1f} / {np.max([C[k][3] for k in ks]):5.1f}")
