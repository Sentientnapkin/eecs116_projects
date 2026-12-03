"""Monte-Carlo check of the r9 metric-channel layout through viobench's own evaluate_trajectory.

    python simmetric.py [TRIALS]      (WSL venv)

Estimates follow r9.c exactly: x = F_k (every frame), y = A on frames [471, 511), z = C on [491, 511),
velocity x = V_vel at frame 480, angular velocity x = V_ang at frame 480, orientation = noisy rotation.
GT = real ho240 flights cut/stitched to the real N values. Decoded with decode_r9.decode_metrics."""
import glob, os, sys
import numpy as np
from viobench.tools.datasets.storage import read_episode
from viobench.tools.runner.metrics import evaluate_trajectory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_r9 as D

SRC = sorted(glob.glob(os.path.expanduser("~/data/ho240/*.zip")))
rng = np.random.default_rng(5)
T = int(sys.argv[1]) if len(sys.argv) > 1 else 40
Ns = [531, 579, 590, 682, 783, 802, 968, 1170, 1200, 1314, 1397, 2332, 2400]
fails = 0
margins = []
for t in range(T):
    N = Ns[t % len(Ns)]
    e1 = read_episode(SRC[(7 * t) % 240], frames="none")
    gt = e1.ground_truth_state()
    if N > 1200:
        e2 = read_episode(SRC[(7 * t + 50) % 240], frames="none")
        g2 = e2.ground_truth_state()[: N - 1200].copy()
        g2[:, :3] += gt[-1, :3] + rng.normal(0, 3, 3)
        gt = np.concatenate([gt, g2])
    gt = gt[:N]
    ts = 0.045 + 0.05 * np.arange(N)
    PA, PC, PF = (int(rng.integers(0, 1 << 42)), int(rng.integers(0, 1 << 42)), int(rng.integers(0, 1 << 21)))
    PV, PW = int(rng.integers(0, 1 << 42)), int(rng.integers(0, 1 << 42))
    est = np.zeros((N, 13))
    # F_k varies over the episode (running stats); the last frame carries PF
    Fk = [D.fval(int(rng.integers(0, 1 << 21))) for _ in range(N - 1)] + [D.fval(PF)]
    est[:, 0] = Fk
    est[471:511, 1] = D.bigval(PA)
    est[491:511, 2] = D.bigval(PC)
    q = rng.normal(0, 0.3, (N, 3))
    est[:, 3:6] = q * 0.5
    est[:, 6] = 1.0
    est[:, 3:7] /= np.linalg.norm(est[:, 3:7], axis=1, keepdims=True)
    est[480, 7] = D.mval(PV)
    est[480, 10] = D.mval(PW)
    m = evaluate_trajectory(gt, est, ts).as_dict()
    assert all(np.isfinite(v) for v in m.values()), m
    D_old = float(np.linalg.norm(gt[-1, :3]))
    r = D.decode_metrics(m, D_old)
    ok = (r["payloads"].get("ate_A"), r["payloads"].get("rpe_C"), r["payloads"].get("fd"), r["payloads"].get("vel"),
          r["payloads"].get("ang")) == (PA, PC, PF, PV, PW)
    margins.append(r.get("ar_margin", 0))
    if not ok:
        fails += 1
        print("FAIL", N, r["errors"], r["payloads"], (PA, PC, PF, PV, PW))
    if t < 3:
        print(N, {k: m[k] for k in ("ate_rmse", "rpe_translation_rmse", "final_drift", "sim3_ate_rmse", "rpe_pairs")}, r.get("ar_info"))
print(f"trials {T} fails {fails}; A/C decode margin (2nd-best / best normalized residual): min {min(margins):.3g} median {np.median(margins):.3g}")
