"""run_eps.py OUTDIR TAG WASM ZIP... : run WASM on each episode zip via the viobench Sandbox (serially), save
OUTDIR/TAG/<ep>.npz (states (N,13) float64, per-frame fuel, init fuel, ate) and print one line per episode.
Use several processes over disjoint zip lists for parallelism (see par.sh)."""
import os, sys, time
import numpy as np
from viobench import abi
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Limits, Sandbox, SandboxError, SandboxTrap
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.metrics import evaluate_trajectory

out, tag, w = sys.argv[1], sys.argv[2], sys.argv[3]
d = os.path.join(out, tag)
os.makedirs(d, exist_ok=True)
engine, limits = Engine(), Limits()
for path in sys.argv[4:]:
    name = os.path.basename(path)[:-4]
    of = os.path.join(d, name + ".npz")
    if os.path.exists(of):
        continue
    ep = next(iter(episodes([path])))
    est = np.full((ep.num_frames, abi.STATE_VALUES), np.nan)
    fuel = np.zeros(ep.num_frames)
    fail, f0 = "", 0
    t0 = time.time()
    try:
        sb = Sandbox(w, engine, limits=limits, log_dir=None)
        config, frames = ep.adapt(sb.resolution)
        r0 = sb.init(config)
        f0 = getattr(r0, "fuel", 0) if r0 is not None else 0
        for i, (t, frame, imu) in enumerate(ep.steps(frames)):
            try:
                r = sb.step(t, frame, imu)
            except SandboxError as e:
                fuel[i] = getattr(e, "fuel", 0)
                raise
            fuel[i] = r.fuel
            est[i] = np.concatenate([r.pose, r.twist])
    except SandboxTrap as e:
        fail = f"trap {e.trap_code}"
    except SandboxError as e:
        fail = str(e).splitlines()[0]
    m = evaluate_trajectory(ep.ground_truth_state(), est, ep.frame_times).as_dict()
    np.savez(of, est=est, fuel=fuel, ate=m["ate_rmse"], rot=m["rotation_rmse"], init_fuel=f0, fail=fail)
    print(f"{tag} {name} N={ep.num_frames} ate={m['ate_rmse']:.4f} rot={np.degrees(m['rotation_rmse']):.1f}deg fmax={fuel.max():.0f} {fail} ({time.time()-t0:.0f}s)", flush=True)
