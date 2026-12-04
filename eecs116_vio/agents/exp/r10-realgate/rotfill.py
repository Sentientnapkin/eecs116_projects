"""rotfill.py DIR ZIPDIR : add rot (rotation_rmse, rad) to every DIR/<tag>/<ep>.npz that lacks it (episode loaded once)."""
import glob, os, sys
import numpy as np
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.metrics import evaluate_trajectory
d, zd = sys.argv[1:3]
for z in sorted(glob.glob(os.path.join(zd, "*.zip"))):
    name = os.path.basename(z)[:-4]
    fs = [f for f in glob.glob(os.path.join(d, "*", name + ".npz")) if "rot" not in np.load(f)]
    if not fs:
        continue
    ep = next(iter(episodes([z]))); gt = ep.ground_truth_state()
    for f in fs:
        a = dict(np.load(f))
        a["rot"] = evaluate_trajectory(gt, a["est"], ep.frame_times).as_dict()["rotation_rmse"]
        np.savez(f, **a)
    print(name, len(fs), flush=True)
