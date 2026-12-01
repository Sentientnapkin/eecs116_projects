"""vpar5.py OUTDIR ZIP... : (from r1-fuelexact/verify/vpar.py, MODE plain only) run each wasm of $WASMS (space-separated,
first = reference) on each episode via the viobench Sandbox; save raw float64 states (N,13) and per-frame fuel per wasm."""
import os, sys, numpy as np
from viobench import abi
from viobench.tools.runner.engine import Engine
from viobench.tools.runner.sandbox import Limits, Sandbox, SandboxError, SandboxTrap
from viobench.tools.datasets.sources import episodes
from viobench.tools.runner.metrics import evaluate_trajectory
W = os.environ["WASMS"].split()
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
engine, limits = Engine(), Limits()
def run(w, path, logdir):
    ep = next(iter(episodes([path])))
    est = np.full((ep.num_frames, abi.STATE_VALUES), np.nan); fuel = np.zeros(ep.num_frames); fail = ""
    try:
        sb = Sandbox(w, engine, limits=limits, log_dir=logdir)
        config, frames = ep.adapt(sb.resolution); sb.init(config)
        for i, (t, frame, imu) in enumerate(ep.steps(frames)):
            try: r = sb.step(t, frame, imu)
            except SandboxError as e: fuel[i] = e.fuel; raise
            fuel[i] = r.fuel; est[i] = np.concatenate([r.pose, r.twist])
    except SandboxTrap as e: fail = f"trap {e.trap_code}"
    except SandboxError as e: fail = str(e).splitlines()[0]
    ate = evaluate_trajectory(ep.ground_truth_state(), est, ep.frame_times).as_dict()["ate_rmse"]
    return est, fuel, fail, ate
for p in sys.argv[2:]:
    n = os.path.basename(p)[:-4]; d = {}
    for k, w in enumerate(W):
        e, f, x, a = run(w, p, f"/tmp/vpar5_{os.getpid()}_{k}")
        d[f"e{k}"] = e; d[f"f{k}"] = f; d[f"x{k}"] = x; d[f"a{k}"] = a
    np.savez(os.path.join(out, n + ".npz"), names=np.array(W), **d)
    print(n, ' '.join(f"{d['a%d' % k]:.4f}/{d['f%d' % k].max():.0f}" for k in range(len(W))), flush=True)
