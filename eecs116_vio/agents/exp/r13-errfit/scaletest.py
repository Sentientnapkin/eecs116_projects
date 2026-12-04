"""Does p' = s * p_est (s = the server-reported sim3_scale of that episode) lower the unaligned ATE?"""
import glob, sys, numpy as np
from viobench.tools.datasets.storage import read_episode
from viobench.tools.runner.metrics import evaluate_trajectory
for d in sys.argv[2:]:
    r0, r1, wins = [], [], 0
    for f in sorted(glob.glob(f"{d}/*.npz")):
        name = f.split("/")[-1][:-4]; ep = read_episode(f"{sys.argv[1]}/{name}.zip")
        gt = ep.ground_truth_state(); est = np.load(f)["est"].copy()
        m = evaluate_trajectory(gt, est, ep.frame_times)
        est2 = est.copy(); est2[:, :3] *= m.sim3_scale
        m2 = evaluate_trajectory(gt, est2, ep.frame_times)
        r0.append(m.ate_rmse); r1.append(m2.ate_rmse); wins += m2.ate_rmse < m.ate_rmse
    print(f"{d.split('/')[-1]}: ATE {np.mean(r0):.3f} -> scaled {np.mean(r1):.3f} ({np.mean(r1)/np.mean(r0)-1:+.1%}), better on {wins}/{len(r0)}")
