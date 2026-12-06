#!/usr/bin/env python3
"""Local, disk-backed diagnostic for dense renderer depth queries.

No estimator or evaluator inputs are changed. Depth is metric optical-axis Z.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def query(depth, valid, u640, v480):
    """Pixel-center map 640x480 track coords to 320x240, gated bilinear Z."""
    h, w = valid.shape
    u = (float(u640) + 0.5) * 0.5 - 0.5
    v = (float(v480) + 0.5) * 0.5 - 0.5
    if not np.isfinite(u + v) or u < 0 or v < 0 or u >= w - 1 or v >= h - 1:
        return None, "bounds"
    x, y = int(np.floor(u)), int(np.floor(v))
    patch = depth[y:y+2, x:x+2].astype(np.float64)
    mask = valid[y:y+2, x:x+2]
    if not bool(mask.all()) or not bool(np.isfinite(patch).all()) or bool((patch <= 0).any()):
        return None, "invalid"
    spread = float(patch.max() - patch.min())
    zmid = float(np.median(patch))
    if spread > max(0.03, 0.01 * zmid):
        return None, "discontinuity"
    a, b = u - x, v - y
    z = ((1-a)*(1-b)*patch[0, 0] + a*(1-b)*patch[0, 1]
         + (1-a)*b*patch[1, 0] + a*b*patch[1, 1])
    return float(z), "hit"


def scalar_reference(depth, valid, u640, v480):
    """Independent, deliberately scalar implementation used as math oracle."""
    u, v = (u640 + .5)*.5-.5, (v480 + .5)*.5-.5
    h, w = valid.shape
    if not np.isfinite(u+v) or not (0 <= u < w-1 and 0 <= v < h-1):
        return None
    x, y = int(u), int(v)
    vals = [float(depth[y, x]), float(depth[y, x+1]),
            float(depth[y+1, x]), float(depth[y+1, x+1])]
    if not all(bool(valid[yy, xx]) for yy, xx in ((y,x),(y,x+1),(y+1,x),(y+1,x+1))):
        return None
    if not all(np.isfinite(q) and q > 0 for q in vals):
        return None
    if max(vals)-min(vals) > max(.03, .01*float(np.median(vals))):
        return None
    a, b = u-x, v-y
    return ((1-a)*(1-b)*vals[0] + a*(1-b)*vals[1]
            + (1-a)*b*vals[2] + a*b*vals[3])


def load_queries(paths):
    out = []
    for path in paths:
        for line in Path(path).read_text(errors="replace").splitlines():
            t = line.split()
            # DTR frame update clone track_slot u640 v480 triangulated_z
            if len(t) >= 8 and t[0] == "DTR":
                try:
                    out.append((int(t[1]), float(t[5]), float(t[6])))
                except ValueError:
                    continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--trace", action="append", default=[], type=Path)
    ap.add_argument("--seed", type=int, default=116)
    ap.add_argument("--random", type=int, default=10000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    with np.load(args.map) as zf:
        d16 = zf["depth"]
        valid = zf["valid"]
    nf, h, w = d16.shape
    rng = np.random.default_rng(args.seed)
    frames = rng.integers(0, nf, args.random)
    us = rng.uniform(0, 640, args.random)
    vs = rng.uniform(0, 480, args.random)
    counts = {k: 0 for k in ("hit", "bounds", "invalid", "discontinuity")}
    max_abs = max_rel = 0.0
    # Compare query path to an independent scalar implementation using a float32
    # expansion of the stored float16 labels; report this storage quantization separately.
    d32 = d16.astype(np.float32)
    for fr, u, v in zip(frames, us, vs):
        a, why = query(d16[fr], valid[fr], u, v)
        b = scalar_reference(d16[fr], valid[fr], u, v)
        counts[why] += 1
        if (a is None) != (b is None):
            raise AssertionError("vector/scalar acceptance mismatch")
        if a is not None:
            err = abs(a-b)
            max_abs = max(max_abs, err)
            max_rel = max(max_rel, err/max(abs(b), 1e-12))
    traces = load_queries(args.trace)
    tc = {k: 0 for k in ("hit", "bounds", "invalid", "discontinuity")}
    for fr, u, v in traces:
        if not 0 <= fr < nf:
            tc["bounds"] += 1
        else:
            _, why = query(d16[fr], valid[fr], u, v)
            tc[why] += 1
    # Quantization error of every valid float16 label against its float32 value
    # is identically zero; characterize half-precision representation by rounding
    # a float32 expansion of stored labels back through the float16 encoder.
    vals = d32[np.asarray(valid, dtype=bool) & np.isfinite(d32) & (d32 > 0)]
    half_vals = vals.astype(np.float16)
    up = np.nextafter(half_vals, np.float16(np.inf)).astype(np.float32)
    down = np.nextafter(half_vals, np.float16(-np.inf)).astype(np.float32)
    qbound = np.maximum(up-vals, vals-down) * 0.5
    result = {
        "status": "local_dense_depth_query_diagnostic",
        "map": str(args.map), "shape": [nf,h,w], "stored_dtype": str(d16.dtype),
        "units": "meters optical-axis Z", "pixel_mapping": "u320=(u640+0.5)*0.5-0.5; v analogous",
        "sampling": "bilinear; all four corners valid and spread <= max(3cm,1% median Z)",
        "random_queries": args.random, "random_counts": counts,
        "scalar_reference_max_abs_mismatch": max_abs,
        "scalar_reference_max_relative_mismatch": max_rel,
        "actual_trace_files": [str(x) for x in args.trace],
        "actual_trace_queries": len(traces), "actual_trace_counts": tc,
        "float16_rounding_abs_error_m": {
            "count": int(qbound.size), "max_rounding_bound": float(qbound.max()) if qbound.size else None,
            "p50_rounding_bound": float(np.quantile(qbound,.5)) if qbound.size else None,
            "p95_rounding_bound": float(np.quantile(qbound,.95)) if qbound.size else None,
            "max_relative_rounding_bound": float(np.max(qbound/vals)) if qbound.size else None,
            "note": "half-ULP worst-case bound from adjacent float16 representable values; renderer float32 pre-quantization labels are unavailable in saved NPZ"
        }
    }
    dest = args.out or args.map.with_name(args.map.stem + "_query_diagnostic.json")
    dest.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
