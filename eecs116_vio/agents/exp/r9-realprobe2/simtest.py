"""Simulated fuel vectors (layout of r9.c, random payloads) -> np.percentile -> decode_real; every N in 531..2400."""
import random, sys
import numpy as np
import decode_r9 as D
D.INIT_BASE = 0; D.W_BASE = 34000000
rng = random.Random(1)
fails = straddle = 0
for N in range(531, 2401):
    P = {}  # plateau payloads
    X2, X3, X4 = rng.randrange(1 << 22), rng.randrange(1 << 24), (rng.randrange(1 << 23) << 4) | 0xA
    nb = np.zeros(N, np.int64)
    for k in range(N):
        cls, j = D.frame_key(k)
        if cls == 1:
            P.setdefault(j, rng.randrange(1 << 15) if j else 0)
            nb[k] = j * D.S_ST + 4 * P[j]
        else:
            nb[k] = {2: D.B2 + 4 * X2, 3: D.B3 + 4 * X3, 4: D.B4 + 4 * X4}[cls]
    fuel = D.W_BASE + 11 * nb
    fuel[0] += 31337  # frame-0 parse cost
    med, p95, p99 = np.percentile(fuel, [50, 95, 99])
    e = {"metrics": {"frames": N, "velocity_rmse": 1.0, "angular_velocity_rmse": 1.0, "final_drift": 1.0, "ate_rmse": 2.0, "rpe_translation_rmse": 2.5, "rpe_pairs": N - 20,
                     "rotation_rmse": 0, "rotation_max": 0, "rpe_rotation_rmse": 0, "distance_travelled": 1},
         "fuel_init": 11 * D.BI, "fuel_per_frame_median": float(med), "fuel_per_frame_p95": float(p95),
         "fuel_per_frame_p99": float(p99), "fuel_per_frame_max": int(fuel.max())}
    d = D.decode_episode(e)
    pl = d["payloads"]
    ok = pl.get("p95") == X2 and pl.get("p99") == X3 and pl.get("max") == X4
    if d["checks"].get("median"):
        j = D.percentile_slots(N, 50)[0][1]
        ok &= pl.get("median") == P[j]
    else:
        straddle += 1
        ok &= "straddles" in d["errors"].get("median", "")
    fails += not ok
    if not ok and fails < 5:
        print("FAIL", N, d["errors"], pl, X2, X3, X4)
print("N 531..2400: fails", fails, " median straddles flagged", straddle)
real = [531, 579, 590, 682, 783, 802, 968, 1170, 1314, 1397, 2332, 2400, 2400, 1200]
print("straddle on real/synthetic N:", [N for N in real if D.percentile_slots(N, 50)[0] != D.percentile_slots(N, 50)[1] and D.percentile_slots(N, 50)[2] != 0])
