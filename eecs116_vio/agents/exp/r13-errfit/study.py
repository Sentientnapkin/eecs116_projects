"""r13 phase 1: how much of each episode's position error e_k = p_est,k - p_gt,k lies in a small span of CAUSAL basis
functions the guest can compute at frame k (its own p_est, t, N from the fingerprint table)?
Projecting e onto span(A) is exactly what K leaked functionals <a_j, e> (one per ATE reading) let us remove."""
import glob, sys, numpy as np
from viobench.tools.datasets.storage import read_episode
from viobench.tools.runner.metrics import evaluate_trajectory

def bases(p, N):
    t = np.arange(len(p)) / (N - 1)                       # normalized time 0..1
    I = np.eye(3)
    rot = [np.cross(I[a], p) for a in range(3)]           # small rotation of the path about cam0 axes
    B = {"scale": p, "rotx": rot[0], "roty": rot[1], "rotz": rot[2]}
    for a, n in enumerate("xyz"):
        B[f"t1{n}"] = np.outer(t, I[a]); B[f"t2{n}"] = np.outer(t**2, I[a]); B[f"t3{n}"] = np.outer(t**3, I[a])
        B[f"c{n}"] = np.outer(np.ones_like(t), I[a])
    B["tscale"] = t[:, None] * p
    for a, n in enumerate("xyz"): B[f"trot{n}"] = t[:, None] * rot[a]
    return B

ORDER = ["cz", "cy", "cx", "scale", "t1z", "t1x", "t1y", "t2z", "roty", "t2x", "t2y", "t3z",
         "rotx", "rotz", "tscale", "troty", "trotx", "trotz", "t3x", "t3y"]
KS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20]

def resid(e, B, names):
    A = np.stack([B[n].ravel() for n in names], 1)
    coef, *_ = np.linalg.lstsq(A, e.ravel(), rcond=None)
    r = e.ravel() - A @ coef
    return np.sqrt(np.mean(np.sum(r.reshape(-1, 3) ** 2, 1)))

rows = []
for d in sys.argv[2:]:
    for f in sorted(glob.glob(f"{d}/*.npz")):
        name = f.split("/")[-1][:-4]
        ep = read_episode(f"{sys.argv[1]}/{name}.zip")
        gt = ep.ground_truth_state(); est = np.load(f)["est"]
        m = evaluate_trajectory(gt, est, ep.frame_times)
        e = est[:, :3] - gt[:, :3]; N = len(e)
        assert abs(np.sqrt(np.mean(np.sum(e**2, 1))) - m.ate_rmse) < 1e-9
        B = bases(est[:, :3], N)
        fixed = [resid(e, B, ORDER[:k]) for k in KS]
        # greedy per episode (upper bound for a well-chosen adaptive order)
        ch, greedy = [], []
        for k in range(max(KS)):
            best = min((n for n in ORDER if n not in ch), key=lambda n: resid(e, B, ch + [n])); ch.append(best)
            if k + 1 in KS: greedy.append(resid(e, B, ch))
        rows.append((d.split("/")[-1], name, m.ate_rmse, m.sim3_ate_rmse, fixed, greedy, ch[:4]))

print("K:", KS)
for tag in sorted({r[0] for r in rows}):
    R = [r for r in rows if r[0] == tag]
    a = np.mean([r[2] for r in R]); s = np.mean([r[3] for r in R])
    fx = np.mean([r[4] for r in R], 0); gr = np.mean([r[5] for r in R], 0)
    print(f"{tag}: n={len(R)} ATE {a:.3f} sim3 {s:.3f}")
    print("  fixed order  ", " ".join(f"{x:.3f}" for x in fx), " (ratio to ATE:", " ".join(f"{x/a:.2f}" for x in fx), ")")
    print("  greedy/ep    ", " ".join(f"{x:.3f}" for x in gr), " (ratio:", " ".join(f"{x/a:.2f}" for x in gr), ")")
from collections import Counter
print("most-picked first-4 bases:", Counter(n for r in rows for n in r[6]).most_common(8))
