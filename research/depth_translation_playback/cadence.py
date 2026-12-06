#!/usr/bin/env python3
"""Compare dense-depth measurement rates using a fixed five-frame horizon."""
import argparse
from collections import Counter, deque
import fcntl
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from playback import (cv2, np, SensorEpisode, Engine, Sandbox, DepthFactorHost,
                      DepthTranslationRuntime, CausalGyro, sha)
from release_check import BASE, IDS, atomically_write

HERE = Path(__file__).resolve().parent
DEPTH = HERE.parent / "stage2_depth_full"
HORIZON = 5
RATES = {1: (1, 2, 5, 10, 20, 40), 5: (5, 10, 20, 40)}
STATUS = {2: "accepted", 3: "innovation_rejected", 4: "missing_clone", 5: "missed_endpoint"}


def grayscale(frame):
    mean = frame.astype(np.float32).mean(axis=2)
    samples = cv2.resize(mean, (128, 96), interpolation=cv2.INTER_AREA)
    return np.clip(np.floor(samples + 0.5), 0, 255).astype(np.uint8)


def evaluate(path, checkpoint, rt, engine, clone_every, frames, sigma):
    module = HERE / f"cadence_builds/clone{clone_every}/out/solution.wasm"
    ep = SensorEpisode(BASE / f"{path.name}.zip", frames)
    names = ("off",) + tuple(str(s) for s in RATES[clone_every])
    guest = {n: Sandbox(module, engine, log_dir=path / n) for n in names}
    resolution = guest["off"].resolution
    for g in guest.values():
        g.init(ep.guest(resolution))
    exports = {n: g.instance.exports(g.store) for n, g in guest.items()}
    host = {n: DepthFactorHost(
        lambda *v, n=n, g=g: g._guard(lambda: exports[n]["dt_queue"](g.store, *v)),
        sigma_m=sigma,
    ) for n, g in guest.items()}
    poses = {n: [] for n in names}
    wasm_fuel = {n: [] for n in names}
    counts = {n: Counter() for n in names}
    time_s = Counter()
    history = deque(maxlen=HORIZON + 1)
    gyro = CausalGyro()
    for i, (timestamp, t) in enumerate(zip(ep.stamps, ep.times)):
        imu, imu_ns = ep.window(i)
        orientation = gyro.to(imu_ns, imu, int(timestamp))
        rgb = cv2.resize(ep.image(i), resolution, interpolation=cv2.INTER_AREA)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        if i % clone_every == 0:
            history.append({
                "timestamp_ns": int(timestamp), "gray": grayscale(rgb),
                "K": ep.K, "Tbc": ep.Tbc, "R": orientation,
            })
        due = {str(s) for s in RATES[clone_every] if i >= HORIZON and i % s == 0}
        measurement = None
        duration = 0.0
        if due:
            # At clone=5, retain one sample on each side of the five-frame interval.
            prior = history[-1 - HORIZON // clone_every]
            assert prior["timestamp_ns"] == ep.stamps[i - HORIZON]
            tick = time.perf_counter()
            measurement = rt._estimate(prior, history[-1])
            duration = time.perf_counter() - tick
        for name, g in guest.items():
            queued = host[name].before_step(float(t), measurement if name in due else None)
            estimate = g.step(float(t), rgb, imu)
            poses[name].append(estimate.pose[:3])
            wasm_fuel[name].append(estimate.fuel)
            if name not in due:
                continue
            time_s[name] += duration
            c = counts[name]
            c["scheduled"] += 1
            c["depth_inferences"] += int(measurement.get("tracked", 0) >= 6)
            if not measurement["valid"]:
                c[measurement["reason"]] += 1
                continue
            if not queued:
                raise RuntimeError(f"{ep.name} frame {i} factor queue failed")
            code = g._guard(lambda: exports[name]["dt_status"](g.store))
            if code not in (2, 3):
                raise RuntimeError(f"{ep.name} frame {i}: {STATUS.get(code, code)}")
            c[STATUS[code]] += 1
    truth = ep.truth()
    arms = {}
    for n in names:
        xyz = np.array(poses[n])
        if not np.isfinite(xyz).all():
            raise RuntimeError(f"{ep.name} {n}: nonfinite trajectory")
        arms[n] = {
            "ate_m": float(np.sqrt(np.mean(np.sum((xyz-truth)**2, axis=1)))),
            "wasm_peak_fuel": max(wasm_fuel[n]),
            "wasm_mean_fuel": statistics.mean(wasm_fuel[n]),
            "host_depth_geometry_s": time_s[n], "counts": dict(counts[n]),
        }
    if rt.checkpoint_sha256 != sha(checkpoint):
        raise RuntimeError("checkpoint changed while processing an episode")
    result = {"id": ep.name, "frames": len(ep.times), "clone_every": clone_every,
              "horizon_frames": HORIZON, "sigma_m": sigma, "checkpoint_sha256": rt.checkpoint_sha256,
              "wasm_sha256": sha(module), "arms": arms}
    atomically_write(path / "result.json", result)
    return result


def run(out, stage, frames, full_sweep):
    target = DEPTH / f"artifacts/{stage}"
    status_path = out / "status.json"
    state = {"status": "waiting_for_checkpoint", "stage": stage, "results": [],
             "fuel_scope": "WASM filter only; depth and geometry are native host work"}
    atomically_write(status_path, state)
    try:
        deadline = time.monotonic() + 4*3600
        while json.loads((target / "training_status.json").read_text())["status"] != "complete":
            if time.monotonic() > deadline:
                raise TimeoutError(f"{stage} did not finish within four hours")
            time.sleep(30)
        checkpoint = target / "checkpoint_best.pt"
        runtime = DepthTranslationRuntime(checkpoint=checkpoint, stage=stage)
        state.update(status="running", checkpoint_sha256=runtime.checkpoint_sha256)
        atomically_write(status_path, state)
        engine = Engine()
        for clones in (1, 5):
            for eid in IDS if full_sweep else IDS[:1]:
                path = out / f"clone{clones}" / eid
                path.mkdir(parents=True, exist_ok=True)
                result = evaluate(path, checkpoint, runtime, engine, clones, frames, 0.35)
                state["results"].append(result)
                atomically_write(status_path, state)
        state["mean_ate_m"] = {
            str(c): {n: statistics.mean(r["arms"][n]["ate_m"] for r in state["results"]
                                       if r["clone_every"] == c)
                     for n in ("off",) + tuple(map(str, RATES[c]))}
            for c in {r["clone_every"] for r in state["results"]}
        }
        state["status"] = "complete"
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        atomically_write(status_path, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--detach", action="store_true")
    a = p.parse_args()
    out = HERE / ("cadence_smoke" if a.smoke else "cadence_full")
    out.mkdir(exist_ok=True)
    if a.detach:
        with (out / "launcher.log").open("ab", buffering=0) as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", __file__, *(["--smoke"] if a.smoke else [])],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        print(json.dumps({"pid": proc.pid, "status": str(out / "status.json")}))
        return
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, "expanded" if a.smoke else "full", 41 if a.smoke else 1200, not a.smoke)


if __name__ == "__main__":
    main()
