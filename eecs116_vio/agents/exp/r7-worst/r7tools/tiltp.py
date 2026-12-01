"""tiltp.py OUT.json NAME... : candidate predictors of the initial tilt error from the IMU of the first 0.25 s / 0.5 s."""
import sys, json, numpy as np, os
from viobench.tools.datasets.sources import episodes
R = {}
for n in sys.argv[2:]:
    p = os.path.expanduser(f"~/data/s3match/{n}.zip")
    if not os.path.exists(p): continue
    ep = next(iter(episodes([p]))); im = np.asarray(ep.imu); t0 = im[0, 0]
    d = {}
    for T in (0.05, 0.25, 0.5):
        w = im[(im[:, 0] >= t0) & (im[:, 0] < t0 + T)]
        f = np.linalg.norm(w[:, 1:4], axis=1); g = np.linalg.norm(w[:, 4:7], axis=1)
        d[f"fdev{T}"] = float(np.sqrt(np.mean((f - 9.81) ** 2))); d[f"fstd{T}"] = float(np.linalg.norm(w[:, 1:4].std(0))); d[f"g{T}"] = float(np.sqrt(np.mean(g ** 2)))
        d[f"fxy{T}"] = float(np.sqrt(np.mean(np.sum(w[:, 1:3] ** 2, 1))))
    R[n] = d
json.dump(R, open(sys.argv[1], "w"))
