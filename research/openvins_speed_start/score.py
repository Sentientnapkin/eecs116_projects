#!/usr/bin/env python3
"""Table of what run.py ran:  python3 score.py <work> <vio_research> [--tag main] [--set tuning|held-out|all] [--windows ...] [--json file]

good            share of runs with a position error (ate_se3) below 0.5 m over the 10 s and an estimate for at least half of the images
usable          median time from the first image until the speed error stays below 0.3 m/s for 0.5 s (inf: never)
speed error     median length of the velocity error in the drone's own axes, 0.3 to 2 s after the first image; no estimate counts as infinite
at start        the same in the first estimate: after the linear step, and after the refinement; only runs that started
bad             runs that started and were off by more than 1 m/s 1 s later (or had no estimate then: 'late')
vs own          good runs won and lost against version 1 at the same window, and the p-value of the sign test
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("work", type=Path)
ap.add_argument("repo", type=Path)
ap.add_argument("--tag", default="main")
ap.add_argument("--set", default="tuning")
ap.add_argument("--windows", nargs="+", type=float, default=[0.3, 0.5, 1.0, 2.0])
ap.add_argument("--versions", nargs="+", default=["own", "zero", "cnn", "noisy", "exact", "depth", "noisy0.2", "noisy0.1"])
ap.add_argument("--json", type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.repo / "bench"))
import bench  # noqa: E402

TUNING = ["MH_01_easy", "MH_05_difficult", "V1_01_easy", "V1_03_difficult", "V2_03_difficult"]
FLIGHTS = {"tuning": TUNING, "held-out": [f for f in bench.CONFIG["flights"] if f not in TUNING], "all": bench.CONFIG["flights"]}[a.set]
TIMES = (0.3, 0.5, 1.0, 2.0)
truths = {}


def truth_of(flight):
    if flight not in truths:
        raw = bench.load_truth(flight)
        x = np.loadtxt(bench.GROUND_TRUTH / f"{flight}.csv", delimiter=",", comments="#", usecols=(8, 9, 10))
        t = (raw[:, 0] - raw[0, 0]) * 1e-9
        first = int(next(l for l in (bench.DATA / flight / "imu0/data.csv").open() if l[0].isdigit()).split(",")[0])
        truths[flight] = np.column_stack([t, raw[:, 1:4], raw[:, 5:8], raw[:, 4]]), x, raw[0, 0], first
    return truths[flight]


def true_speed(flight, t):
    truth, v, *_ = truth_of(flight)
    _, R = bench.interpolate(t, truth)
    return np.einsum("nji,nj->ni", R, np.stack([np.interp(t, truth[:, 0], v[:, k]) for k in range(3)], 1)), R


def one(csv, flight):
    truth, _, zero, first = truth_of(flight)
    out = dict(good=False, ate=np.inf, first=np.inf, usable=np.inf, **{f"v{x:g}": np.inf for x in TIMES}, linear=np.nan, refined=np.nan, tilt=np.nan, crash=False)
    if not csv.exists():
        return out | dict(crash=True)
    x = np.genfromtxt(csv, delimiter=",", skip_header=1)
    t = x[:, 0] = (x[:, 0] - zero) * 1e-9
    result = bench.evaluate(x[:, :10].copy(), truth)
    has = np.isfinite(x[:, 3:10]).all(1)
    out["ate"] = result.get("ate_se3", np.inf)
    out["good"] = bool(out["ate"] < 0.5 and result["coverage"] >= 0.5)
    if has.any():
        out["first"] = t[has.argmax()] - t[0]
    v, _ = true_speed(flight, t)
    e = np.where(has, np.linalg.norm(x[:, -3:] - v, axis=1), np.inf)
    e[np.isnan(e)] = np.inf
    for s in TIMES:
        out[f"v{s:g}"] = e[np.abs(t - t[0] - s).argmin()]
    for i in range(len(t)):
        if t[-1] - t[i] >= 0.5 and (e[(t >= t[i]) & (t <= t[i] + 0.5)] < 0.3).all():
            out["usable"] = t[i] - t[0]
            break
    window = [list(map(float, l.split()[1:])) for l in csv.with_suffix(".log").open() if l.startswith("WINDOW")]
    if window and has.any():
        w = np.array(window[-1])
        v, R = true_speed(flight, np.array([w[0] + (first - zero) * 1e-9]))
        for name, k in (("refined", 1), ("linear", 11)):
            Q = bench.rotations(w[None, k + 3:k + 7])[0]  # IMU to world
            out[name] = np.linalg.norm(Q.T @ w[k + 7:k + 10] - v[0])
        out["tilt"] = np.degrees(np.arccos(np.clip(bench.rotations(w[None, 4:8])[0][2] @ R[0][2], -1, 1)))
    return out


def number(x, d=2):
    return f"{x:.{d}f}" if np.isfinite(x) else "none"


table = {}
print("| window | version | good runs | vs own | first pose, s | usable, s | speed error 0.3 s | 0.5 s | 1 s | 2 s | off by > 1 m/s at 1 s | late at 1 s | at start: linear | refined | tilt, deg | median ATE, m |")
print("|---" * 16 + "|")
for w in a.windows:
    own = None
    for version in a.versions:
        folder = a.work / "runs" / a.tag / f"{version}_{w:g}"
        runs = [dict(flight=f, start=i, **one(folder / f"{f}.{i:02d}.csv", f)) for f in FLIGHTS for i in range(20) if (folder / f"{f}.{i:02d}.log").exists()]
        if len(runs) != 20 * len(FLIGHTS):
            continue
        table[f"{version}_{w:g}"] = runs
        c = {k: np.array([r[k] for r in runs], float) for k in runs[0] if k != "flight"}
        own = c["good"] if version == "own" else own
        versus = ""
        if own is not None and version != "own":
            won, lost = int(((c["good"] == 1) & (own == 0)).sum()), int(((c["good"] == 0) & (own == 1)).sum())
            n = won + lost
            p = min(1, 2 * sum(comb(n, k) for k in range(min(won, lost) + 1)) / 2 ** n) if n else 1
            versus = f"+{won} -{lost}, p={p:.2g}"
        started = np.isfinite(c["v1"])
        print(f"| {w:g} | {version} | {int(c['good'].sum())}/{len(runs)} | {versus} | {number(np.median(c['first']))} | {number(np.median(c['usable']))} | "
              + " | ".join(number(np.median(c[f'v{s:g}'])) for s in TIMES)
              + f" | {int((c['v1'][started] > 1).sum())} | {int((~started).sum())} | {np.nanmedian(c['linear']):.2f} | {np.nanmedian(c['refined']):.2f} | {np.nanmedian(c['tilt']):.1f} | {number(np.median(c['ate']))} |")
if a.json:
    a.json.write_text(json.dumps({k: [{n: (None if isinstance(x, float) and not np.isfinite(x) else round(x, 4) if isinstance(x, float) else x) for n, x in r.items()} for r in v] for k, v in table.items()}, default=float))
