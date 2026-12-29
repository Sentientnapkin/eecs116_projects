#!/usr/bin/env python3
"""Runs versions x windows x flights x starts:  python3 run.py <work> <vio_research> <run_start> [--set tuning|held-out|all] [--windows 0.3 ...]
[--versions own zero ...] [--size 376 240] [--tag name] [--bias known]. Finished runs are kept. Every run is one process with one thread."""
import argparse
import os
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("work", type=Path)
ap.add_argument("repo", type=Path)
ap.add_argument("program")
ap.add_argument("--set", default="tuning")
ap.add_argument("--windows", nargs="+", type=float, default=[0.3, 0.5, 1.0, 2.0])
ap.add_argument("--versions", nargs="+", default=["own", "zero", "cnn", "noisy", "exact", "depth", "noisy0.2", "noisy0.1"])
ap.add_argument("--size", nargs=2, default=["376", "240"])
ap.add_argument("--tag", default="main")
ap.add_argument("--bias", default="")
ap.add_argument("--iterations", default="300")
ap.add_argument("--features", default="20")
ap.add_argument("--weight", default="")
ap.add_argument("--sigma", default="")
ap.add_argument("--gate", default="0,0")
ap.add_argument("--inflate", default="1")
a = ap.parse_args()
sys.path.insert(0, str(a.repo / "bench"))
import bench  # noqa: E402

TUNING = ["MH_01_easy", "MH_05_difficult", "V1_01_easy", "V1_03_difficult", "V2_03_difficult"]
FLIGHTS = {"tuning": TUNING, "held-out": [f for f in bench.CONFIG["flights"] if f not in TUNING], "all": bench.CONFIG["flights"]}[a.set]


def one(job):
    version, window, flight, number, start, images, bias = job
    out = a.work / "runs" / a.tag / f"{version}_{window:g}" / f"{flight}.{number:02d}.csv"
    if out.with_suffix(".log").exists():
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("START_")} | {
        "BENCH_FLIGHT": str(bench.DATA / flight), "START_WINDOW": str(window), "START_BIAS": bias, "START_ITERATIONS": a.iterations, "START_FEATURES": a.features, "START_WEIGHT": a.weight, "START_SIGMA": a.sigma, "START_GATE": a.gate, "START_INFLATE": a.inflate, "OMP_NUM_THREADS": "1"}
    if version == "depth":
        env["START_DEPTH"] = str(a.work / "depth" / flight)
    elif version != "own":
        env["START_SPEEDS"] = str(a.work / "speeds" / version / f"{flight}.csv")
    part = out.with_suffix(".part")
    with part.open("w") as log:
        try:
            code = subprocess.run([a.program, str(bench.DATA / flight), str(out), *a.size, f"{start:.6f}", "0", str(images)], env=env,
                                  stdout=subprocess.DEVNULL, stderr=log, timeout=300).returncode
        except subprocess.TimeoutExpired:
            code = -99
        print("exit", code, file=log)
    part.rename(out.with_suffix(".log"))
    return code != 0


jobs = []
for flight in FLIGHTS:
    starts = bench.moving_starts(flight, types.SimpleNamespace(moving_starts=10, runs=20))
    truth = np.loadtxt(bench.GROUND_TRUTH / f"{flight}.csv", delimiter=",", comments="#")
    bias = ",".join(f"{x:.6f}" for x in np.median(truth[:, 11:17], 0)) if a.bias == "known" else ""
    images = [bench.images_within(flight, s, 10) for s in starts]
    jobs += [(v, w, flight, i, s, n, bias) for i, (s, n) in enumerate(zip(starts, images)) for v in a.versions for w in a.windows]
with ThreadPoolExecutor(4) as pool:
    print(len(jobs), "runs,", sum(pool.map(one, jobs)), "ended with an error")
