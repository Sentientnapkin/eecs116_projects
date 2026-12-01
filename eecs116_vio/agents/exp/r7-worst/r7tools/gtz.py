"""gtz.py NAME... : GT world vertical stats per scene (camera_poses_world): z range, std, rms vz, |vz| 30s-mean."""
import sys, os, numpy as np
from viobench.tools.datasets.sources import episodes
S = {}
for n in sys.argv[1:]:
    p = os.path.expanduser(f"~/data/s3match/{n}.zip")
    if not os.path.exists(p): continue
    ep = next(iter(episodes([p]))); P = np.asarray(ep.camera_poses_world())[:, :3]; t = np.asarray(ep.frame_times)
    vz = np.gradient(P[:, 2], t); vh = np.linalg.norm(np.gradient(P[:, :2], t, axis=0), axis=1)
    w = 200; mz = np.array([abs(P[i + w, 2] - P[i, 2]) / (t[i + w] - t[i]) for i in range(0, len(P) - w, 50)])
    sc = n.split("-")[1]; S.setdefault(sc, []).append((np.ptp(P[:, 2]), P[:, 2].std(), np.sqrt(np.mean(vz ** 2)), np.sqrt(np.mean(vh ** 2)), mz.mean()))
for sc, v in S.items():
    v = np.array(v); print(sc, len(v), "z range %.2f std %.2f vz rms %.3f vh rms %.2f |dz/dt| over 10s %.3f" % tuple(v.mean(0)))
