#!/usr/bin/env python3
"""Streaming metric-depth trainer for the staged cached-image depth study."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np

try:
    from .model import build_model
except ImportError:
    from model import build_model


HERE = Path(__file__).resolve().parent
STAGES = ("bootstrap", "expanded", "full")
H, W, OH, OW = 96, 128, 48, 64
PAUSE_REQUESTED = False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_save(torch, path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def _signal(_sig, _frame):
    global PAUSE_REQUESTED
    PAUSE_REQUESTED = True


def config_load(config):
    if isinstance(config, dict):
        c = dict(config); config_path = Path(c.get("_config_path", HERE / "config.json")).resolve()
    else:
        config_path = Path(config).resolve(); c = json.loads(config_path.read_text())
    if "training" in c:
        root = c; base = config_path.parent
        t = dict(root["training"])
        t["output_dir"] = root.get("output_dir", base)
        d = root.get("data", {})
        t["data_root"] = root.get("data_root", d.get("output_dir", base / "data"))
        t["manifest_path"] = root.get("manifest_path")
        t["stage_manifests"] = root.get("stage_manifest_paths", root.get("stage_manifests", {}))
        t["control_dir"] = root.get("control_dir", base)
        t["config_path"] = str(config_path)
        c = t
    else:
        base = config_path.parent; c["config_path"] = str(config_path)
        c.setdefault("output_dir", base / "artifacts")
        c.setdefault("data_root", base / "data")
        c.setdefault("control_dir", c["output_dir"])
    for k in ("output_dir", "data_root", "control_dir"):
        p = Path(c[k]); c[k] = str(p if p.is_absolute() else (base / p).resolve())
    c.setdefault("epochs", 200); c.setdefault("batch_size", 16); c.setdefault("learning_rate", 0.001)
    c.setdefault("weight_decay", 0.0001); c.setdefault("seed", 116); c.setdefault("device", "cuda")
    c.setdefault("workers", 2); c.setdefault("shard_cache_size", 8); c.setdefault("validate_every", 1)
    c.setdefault("checkpoint_every_steps", 1000); c.setdefault("log_every_steps", 50)
    c.setdefault("width", 16); c.setdefault("min_depth_m", 0.1); c.setdefault("max_depth_m", 100.0)
    c.setdefault("amp", True); c.setdefault("warmup_fraction", 0.05); c.setdefault("resume", True)
    c.setdefault("loss_log_weight", 0.7); c.setdefault("loss_relative_weight", 0.3)
    c.setdefault("max_depth_for_loss_m", 100.0); c.setdefault("min_depth_for_loss_m", 0.1)
    c.setdefault("stage_manifests", {})
    return c, config_path


def manifest_path_for(c, stage):
    paths = c.get("stage_manifests", {})
    raw = paths.get(stage) if isinstance(paths, dict) else None
    if raw:
        p = Path(raw)
    else:
        p = Path(c["data_root"]) / f"dataset_manifest_{stage}.json"
        if not p.exists():
            common = c.get("manifest_path")
            p = Path(common) if common else Path(c["data_root"]) / "dataset_manifest.json"
    return p if p.is_absolute() else Path(c["config_path"]).parent / p


def read_manifest(c, stage):
    mp = manifest_path_for(c, stage)
    m = json.loads(mp.read_text())
    if m.get("stage") not in (None, stage):
        raise RuntimeError(f"manifest stage {m.get('stage')!r} does not match requested {stage!r}")
    splits = m.get("splits", m)
    result = {"manifest": m, "path": mp}
    for split in ("train", "val"):
        rows = splits.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"manifest missing nonempty {split} shard list")
        recs = []
        for row in rows:
            p = Path(row["path"])
            if not p.is_absolute(): p = (mp.parent / p).resolve()
            recs.append({"id": str(row["id"]), "path": p, "asset_key": str(row.get("asset_key", row["id"])),
                         "setting_class": row.get("setting_class", row.get("class")), "sha256": row.get("sha256"),
                         "sample_count": row.get("sample_count", row.get("count", row.get("frames")))})
        result[split] = recs
    if len({r["id"] for r in result["train"]}) != len(result["train"]): raise ValueError("duplicate TRAIN IDs")
    if len({r["id"] for r in result["val"]}) != len(result["val"]): raise ValueError("duplicate VAL IDs")
    train_assets = {r["asset_key"] for r in result["train"]}; val_assets = {r["asset_key"] for r in result["val"]}
    overlap = sorted(train_assets & val_assets)
    if overlap: raise RuntimeError(f"TRAIN/VAL asset leakage: {overlap[:10]}")
    result["train_asset_keys"] = sorted(train_assets); result["val_asset_keys"] = sorted(val_assets)
    result["manifest_sha256"] = sha256(mp)
    return result


class ShardStore:
    def __init__(self, capacity):
        self.capacity = max(1, int(capacity)); self.cache = collections.OrderedDict()
        self.loaded = 0; self.evicted = 0; self.verified = set()

    def get(self, rec):
        key = str(rec["path"])
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        if not Path(key).is_file(): raise FileNotFoundError(key)
        if rec.get("sha256") and key not in self.verified:
            if sha256(Path(key)) != rec["sha256"]: raise RuntimeError(f"shard SHA256 mismatch: {key}")
            self.verified.add(key)
        with np.load(key, allow_pickle=False) as z: a = {k: z[k].copy() for k in z.files}
        gray = a.get("gray", a.get("rgb"))
        if gray is None: raise RuntimeError(f"{rec['id']}: missing gray/rgb image")
        if gray.ndim == 4 and gray.shape[-1] in (1, 3):
            gray = gray[..., 0] if gray.shape[-1] == 1 else np.round(gray[..., :3].mean(-1)).astype(gray.dtype)
        if gray.ndim != 3 or gray.shape[1:] != (H, W): raise RuntimeError(f"{rec['id']}: expected grayscale N×96×128, got {gray.shape}")
        if "depth_m" not in a and "depth" in a: a["depth_m"] = a["depth"]
        if "depth_m" not in a: raise RuntimeError(f"{rec['id']}: missing depth/depth_m")
        for k in ("depth_m", "valid", "edge"):
            if k not in a or a[k].shape != gray.shape: raise RuntimeError(f"{rec['id']}: {k} shape missing/mismatched")
        if "K_128" not in a and "K" in a: a["K_128"] = a["K"]
        if "K_128" not in a or np.asarray(a["K_128"]).shape not in ((3, 3), (len(gray), 3, 3)):
            raise RuntimeError(f"{rec['id']}: K_128 must be 3×3 or per-frame N×3×3")
        if rec["sample_count"] is not None and int(rec["sample_count"]) != len(gray):
            raise RuntimeError(f"{rec['id']}: manifest/sample count mismatch")
        a["gray"] = gray; a["id"] = rec["id"]; a["asset_key"] = rec["asset_key"]
        self.cache[key] = a; self.loaded += 1
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False); self.evicted += 1
        return a


def make_refs(records, store, cap_per_flight=None):
    refs = []
    for fi, rec in enumerate(records):
        a = store.get(rec); n = len(a["gray"])
        if cap_per_flight is not None: n = min(n, int(cap_per_flight))
        refs.extend((fi, j) for j in range(n))
    return np.asarray(refs, dtype=np.int32)


def epoch_order(refs, flight_count, seed, epoch, block_flights=8):
    counts = np.bincount(refs[:, 0], minlength=flight_count)
    starts = np.r_[0, np.cumsum(counts)]
    rng = np.random.default_rng(int(seed) + int(epoch) * 10007)
    flights = rng.permutation(flight_count); blocks = []
    for lo in range(0, flight_count, block_flights):
        rows = np.concatenate([refs[starts[fi]:starts[fi+1]] for fi in flights[lo:lo+block_flights]])
        rng.shuffle(rows); blocks.append(rows)
    return np.concatenate(blocks, axis=0)


def _K_for_frame(a, j):
    K = np.asarray(a["K_128"], dtype=np.float32)
    return K if K.ndim == 2 else K[j]


def make_batch(torch, store, records, refs, device, c):
    gray, raysx, raysy, depth, masks = [], [], [], [], []
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    for fi, j0 in refs:
        j = int(j0); rec = records[int(fi)]; a = store.get(rec)
        K = _K_for_frame(a, j); fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        if fx <= 0 or fy <= 0 or not np.isfinite(K).all(): raise RuntimeError(f"{rec['id']}: invalid K")
        gx = (xx - cx) / fx; gy = (yy - cy) / fy
        img = a["gray"][j].astype(np.float32)
        if img.max(initial=0) > 1.0: img = img / 255.0
        z = np.asarray(a["depth_m"][j], dtype=np.float32)
        valid = np.asarray(a["valid"][j], dtype=bool) & ~np.asarray(a["edge"][j], dtype=bool)
        valid &= np.isfinite(z) & (z >= float(c["min_depth_for_loss_m"])) & (z <= float(c["max_depth_for_loss_m"]))
        gray.append(img); raysx.append(gx); raysy.append(gy); depth.append(np.where(valid, z, 0.0)); masks.append(valid.astype(np.float32))
    x_np = np.stack([gray, raysx, raysy], axis=1).astype(np.float32)
    im = torch.from_numpy(x_np).to(device)
    z = torch.from_numpy(np.asarray(depth, np.float32)[:, None]).to(device)
    m = torch.from_numpy(np.asarray(masks, np.float32)[:, None]).to(device)
    # Area reduction makes the 64×48 targets and validity mask explicit. An output
    # cell is trained only when at least half its source pixels are valid and not edge.
    cov = torch.nn.functional.avg_pool2d(m, 2, 2)
    zt = torch.nn.functional.avg_pool2d(z, 2, 2) / cov.clamp_min(1e-6)
    mt = (cov >= 0.5) & (zt >= float(c["min_depth_for_loss_m"])) & (zt <= float(c["max_depth_for_loss_m"]))
    zt = torch.where(mt, zt, torch.ones_like(zt))
    return im, zt[:, 0], mt[:, 0].to(torch.float32)


def validity_audit(records, store, c):
    """Count excluded pixels explicitly; edge/range rejection is never hidden."""
    by_class = collections.defaultdict(lambda: collections.Counter())
    total = collections.Counter()
    for rec in records:
        a = store.get(rec); z = np.asarray(a["depth_m"], dtype=np.float32)
        v = np.asarray(a["valid"], dtype=bool); edge = np.asarray(a["edge"], dtype=bool)
        finite_range = np.isfinite(z) & (z >= float(c["min_depth_for_loss_m"])) & (z <= float(c["max_depth_for_loss_m"]))
        use = v & ~edge & finite_range
        counts = {"pixels_total": int(z.size), "valid_flag_pixels": int(v.sum()), "edge_pixels": int(edge.sum()),
                  "finite_in_range_pixels": int(finite_range.sum()), "usable_pixels": int(use.sum())}
        counts["excluded_pixels_any_reason"] = counts["pixels_total"] - counts["usable_pixels"]
        cls = str(rec.get("setting_class") or "unknown")
        for k, val in counts.items(): by_class[cls][k] += val; total[k] += val
    def finish(counts):
        d = dict(counts)
        d["excluded_fraction"] = 1.0 - d["usable_pixels"] / max(d["pixels_total"], 1)
        d["usable_fraction"] = d["usable_pixels"] / max(d["pixels_total"], 1)
        return d
    return {"all": finish(total), "per_setting_class": {k: finish(v) for k, v in by_class.items()},
            "loss_depth_range_m": [float(c["min_depth_for_loss_m"]), float(c["max_depth_for_loss_m"])],
            "edge_mask_policy": "exclude all input pixels marked edge before mask-aware 2x2 area pooling; output cells require >=50% support"}


def depth_loss(torch, log_pred, z_true, mask, c):
    log_true = torch.log(z_true.clamp_min(float(c["min_depth_for_loss_m"])))
    e_log = log_pred - log_true
    rel = (torch.exp(log_pred) - z_true) / z_true.clamp_min(float(c["min_depth_for_loss_m"]))
    # Robust but metric: no per-image scale alignment or scale-free loss term.
    a = torch.nn.functional.smooth_l1_loss(e_log, torch.zeros_like(e_log), beta=0.1, reduction="none")
    b = torch.nn.functional.smooth_l1_loss(rel, torch.zeros_like(rel), beta=0.1, reduction="none")
    den = mask.sum().clamp_min(1.0)
    return (float(c["loss_log_weight"]) * (a * mask).sum() + float(c["loss_relative_weight"]) * (b * mask).sum()) / den


def metric_summary(pred_m, true_m, valid):
    p = pred_m[valid]; y = true_m[valid]
    if not len(p): return {"valid_pixels": 0}
    e = p - y; loge = np.log(np.maximum(p, 1e-8)) - np.log(np.maximum(y, 1e-8))
    are = np.abs(e) / np.maximum(y, 1e-8)
    return {"valid_pixels": int(len(p)), "abs_rel": float(are.mean()),
            "rmse_m": float(np.sqrt(np.mean(e * e))), "log_rmse": float(np.sqrt(np.mean(loge * loge))),
            "signed_depth_bias_m": float(e.mean()), "signed_relative_bias": float(np.mean(e / np.maximum(y, 1e-8))),
            "geometric_scale_bias": float(np.exp(loge.mean()) - 1.0),
            "absolute_relative_error_percentiles": {str(q): float(np.quantile(are, q)) for q in (.5, .9, .95, .99)}}


def evaluate(torch, model, records, refs, store, device, c, batch_size, stage):
    """Evaluate one flight shard at a time to keep peak host memory bounded."""
    model.eval(); per_flight = {}; grouped = collections.defaultdict(list)
    counts = np.bincount(refs[:, 0], minlength=len(records)); starts = np.r_[0, np.cumsum(counts)]
    with torch.no_grad():
        for fi, rec in enumerate(records):
            lo, hi = int(starts[fi]), int(starts[fi+1])
            if lo == hi: continue
            flight_refs = refs[lo:hi]
            preds = []; truth = []; masks = []
            for j in range(0, len(flight_refs), batch_size):
                im, z, m = make_batch(torch, store, records, flight_refs[j:j+batch_size], device, c)
                preds.append(torch.exp(model(im)).cpu().numpy())
                truth.append(z.cpu().numpy()); masks.append(m.cpu().numpy() > 0.5)
            p = np.concatenate(preds); y = np.concatenate(truth); v = np.concatenate(masks)
            s = metric_summary(p, y, v)
            s.update({"flight_id": rec["id"], "asset_key": rec["asset_key"], "setting_class": rec.get("setting_class"),
                      "frame_count": int(len(flight_refs))})
            per_flight[rec["id"]] = s; grouped[rec["asset_key"]].append(s)
    fields = ("abs_rel", "rmse_m", "log_rmse", "signed_depth_bias_m", "signed_relative_bias", "geometric_scale_bias")
    per_asset = {}
    for asset, rows in grouped.items():
        per_asset[asset] = {"flight_count": len(rows), "setting_class": rows[0].get("setting_class")}
        for key in fields:
            per_asset[asset][key] = float(np.mean([r[key] for r in rows if isinstance(r.get(key), (int, float))]))
        per_asset[asset]["median_abs_rel"] = float(np.mean([r["absolute_relative_error_percentiles"]["0.5"] for r in rows]))
        per_asset[asset]["p90_abs_rel"] = float(np.mean([r["absolute_relative_error_percentiles"]["0.9"] for r in rows]))
        per_asset[asset]["p95_abs_rel"] = float(np.mean([r["absolute_relative_error_percentiles"]["0.95"] for r in rows]))
        per_asset[asset]["frame_count"] = int(sum(r["frame_count"] for r in rows))
    def macro(key):
        vals = [x[key] for x in per_asset.values() if isinstance(x.get(key), (int, float))]
        return float(np.mean(vals)) if vals else None
    classes = {}
    for row in per_asset.values(): classes.setdefault(str(row.get("setting_class")), []).append(row)
    per_class = {k: {key: float(np.mean([r[key] for r in rows])) for key in fields if rows}
                 for k, rows in classes.items()}
    return {"stage": stage, "asset_count": len(per_asset), "flight_count": len(per_flight),
            "frame_count": int(len(refs)), "scene_balanced_abs_rel": macro("abs_rel"),
            "scene_balanced_rmse_m": macro("rmse_m"), "scene_balanced_log_rmse": macro("log_rmse"),
            "scene_balanced_signed_depth_bias_m": macro("signed_depth_bias_m"),
            "scene_balanced_signed_relative_bias": macro("signed_relative_bias"),
            "scene_balanced_geometric_scale_bias": macro("geometric_scale_bias"),
            "scene_balanced_median_abs_rel": macro("median_abs_rel"),
            "scene_balanced_p90_abs_rel": macro("p90_abs_rel"),
            "scene_balanced_p95_abs_rel": macro("p95_abs_rel"),
            "per_class_scene_balanced": per_class, "per_asset": per_asset, "per_flight": per_flight,
            "scale_alignment": "none; metric optical Z evaluated in original global scale"}


def checkpoint_state(torch, model, optimizer, scaler, stage, manifest_hash, epoch, step,
                     best_metric, best_epoch, seed, next_offset=0, sampler_epoch=None,
                     examples_seen=0, loss_sum=0.0, batch_count=0, val_ids=None, val_assets=None,
                     warmstart_from=None, train_ids=None, warmstart_sha256=None):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "stage": stage, "manifest_sha256": manifest_hash, "epoch_completed": epoch,
            "optimizer_steps": step, "best_validation_abs_rel": best_metric, "best_epoch": best_epoch,
            "seed": int(seed), "next_sample_offset": int(next_offset), "sampler_epoch": sampler_epoch,
            "examples_seen": int(examples_seen), "epoch_loss_sum": float(loss_sum), "epoch_batch_count": int(batch_count),
            "val_ids": val_ids or [], "val_asset_keys": val_assets or [], "warmstart_from": warmstart_from,
            "warmstart_checkpoint_sha256": warmstart_sha256,
            "train_ids": train_ids or [],
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng_state": np.random.get_state(), "python_rng_state": random.getstate(),
            "training_source_sha256": sha256(Path(__file__)),
            "model_source_sha256": sha256(HERE / "model.py")}


def _same_optimizer(a, b):
    for k in a["state"]:
        if k not in b["state"]: return False
        for kk, v in a["state"][k].items():
            w = b["state"][k][kk]
            if hasattr(v, "shape") and not torch_equal(v, w): return False
            if not hasattr(v, "shape") and v != w: return False
    return True


def torch_equal(a, b):
    import torch
    return torch.equal(a, b)


def resume_check(config, stage="bootstrap"):
    import torch
    c, _ = config_load(config); data = read_manifest(c, stage)
    torch.set_num_threads(max(1, min(int(c["workers"]), 2)))
    store = ShardStore(2); records = data["train"][:1]
    refs = make_refs(records, store, cap_per_flight=8)
    order = epoch_order(refs, 1, int(c["seed"]), 7, 1)
    device = "cpu"; norm = {"seed": int(c["seed"])}
    batches = []
    for lo in range(0, min(len(order), 8), 2):
        batches.append(make_batch(torch, store, records, order[lo:lo+2], device, c))
    def init():
        torch.manual_seed(712); np.random.seed(712); random.seed(712)
        model = build_model(torch, int(c["width"]), float(c["min_depth_m"]), float(c["max_depth_m"]))
        opt = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        return model, opt, scaler
    def step(model, opt, batch):
        im, z, m = batch; opt.zero_grad(set_to_none=True)
        p = model(im); loss = depth_loss(torch, p, z, m, c); loss.backward(); opt.step()
    if len(batches) < 4: raise RuntimeError("resume check needs at least eight real frames")
    full, fo, fs = init()
    for b in batches[:4]: step(full, fo, b)
    partial, po, ps = init()
    for b in batches[:2]: step(partial, po, b)
    state = checkpoint_state(torch, partial, po, ps, stage, data["manifest_sha256"], 0, 2,
        float("inf"), 0, c["seed"], 4, 7, 4, val_ids=[r["id"] for r in data["val"]],
        val_assets=data["val_asset_keys"])
    out = Path(c["output_dir"]) / "artifacts" / stage / "resume_check"; out.mkdir(parents=True, exist_ok=True)
    path = out / "checkpoint.pt"; atomic_save(torch, path, state)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    resumed, ro, rs = init(); resumed.load_state_dict(saved["model"]); ro.load_state_dict(saved["optimizer"]); rs.load_state_dict(saved["scaler"])
    torch.set_rng_state(saved["torch_rng_state"]); np.random.set_state(saved["numpy_rng_state"]); random.setstate(saved["python_rng_state"])
    for b in batches[2:4]: step(resumed, ro, b)
    exact_weights = all(torch.equal(a, b) for a, b in zip(full.parameters(), resumed.parameters()))
    exact_optimizer = _same_optimizer(fo.state_dict(), ro.state_dict())
    proof = {"status": "passed" if exact_weights and exact_optimizer else "failed",
             "actual_model": True, "real_depth_batch": True, "uninterrupted_steps": 4,
             "resume_step": saved["optimizer_steps"], "sampler_epoch": saved["sampler_epoch"],
             "next_sample_offset": saved["next_sample_offset"], "exact_weights": exact_weights,
             "exact_optimizer_state": exact_optimizer, "manifest_sha256": data["manifest_sha256"],
             "training_source_sha256": sha256(Path(__file__)), "model_source_sha256": sha256(HERE / "model.py")}
    atomic_json(out / "resume_check.json", proof)
    if proof["status"] != "passed": raise RuntimeError("exact resume check failed")
    return proof


def train(config, stage="bootstrap", smoke=False, device_override=None):
    if stage not in STAGES: raise ValueError(f"stage must be one of {STAGES}")
    c, config_path = config_load(config); c["config_path"] = str(config_path)
    if device_override: c["device"] = device_override
    if smoke: c["device"] = device_override or "cpu"
    import torch
    torch.set_num_threads(max(1, min(int(c["workers"]), 2)))
    torch.manual_seed(int(c["seed"])); np.random.seed(int(c["seed"])); random.seed(int(c["seed"]))
    if c["device"] == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
        if torch.cuda.device_count() != 1: raise RuntimeError("supervisor must expose GPU 5 as sole visible CUDA device")
        device = "cuda:0"
    else: device = "cpu"
    data = read_manifest(c, stage); train_records = data["train"]; val_records = data["val"]
    if stage == "bootstrap":
        if len(train_records) != 32 or len(val_records) != 8: raise RuntimeError("bootstrap requires exactly 32 TRAIN / 8 VAL assets")
        if int(data["manifest"].get("frames_per_flight", 20)) != 20: raise RuntimeError("bootstrap must be frozen at 20 frames per flight")
        if any(r["sample_count"] is not None and int(r["sample_count"]) != 20 for r in train_records + val_records):
            raise RuntimeError("every bootstrap asset must contribute exactly 20 frames")
    elif stage == "expanded" and (len(train_records) > 512 or len(val_records) != 8):
        raise RuntimeError("expanded stage requires <=512 TRAIN assets and the frozen 8 VAL assets")
    elif stage == "expanded" and len(train_records) <= 32:
        raise RuntimeError("expanded stage must add training assets beyond the 32-asset bootstrap")
    elif stage == "full":
        m = data["manifest"]
        if m.get("full_stage_ready") is not True and (m.get("built_subset") is not False or m.get("status") != "data_ready"):
            raise RuntimeError("full stage requires explicit complete data_ready/full_stage_ready manifest")
        if len(val_records) != 8: raise RuntimeError("full stage must retain the same 8 VAL assets")
    outdir = Path(c["output_dir"]) / "artifacts" / stage; outdir.mkdir(parents=True, exist_ok=True)
    controls = Path(c["control_dir"]); controls.mkdir(parents=True, exist_ok=True)
    store = ShardStore(c["shard_cache_size"])
    audit_train_records = train_records[:2] if smoke else train_records
    audit_val_records = val_records[:1] if smoke else val_records
    pixel_audit = {"train": validity_audit(audit_train_records, store, c),
                   "validation": validity_audit(audit_val_records, store, c),
                   "subset_only": bool(smoke),
                   "pixel_center_convention": "integer pixel coordinates are centers; ray=(u-cx)/fx,(v-cy)/fy on cached 128x96 grid"}
    train_refs = make_refs(train_records, store, cap_per_flight=20 if stage == "bootstrap" else None)
    val_refs = make_refs(val_records, store, cap_per_flight=20 if stage == "bootstrap" else None)
    if not len(train_refs) or not len(val_refs): raise RuntimeError("empty depth sample split")
    net = build_model(torch, int(c["width"]), float(c["min_depth_m"]), float(c["max_depth_m"])).to(device)
    smoke_refs = train_refs[:min(4, len(train_refs))]
    im, z, mask = make_batch(torch, store, train_records, smoke_refs, device, c)
    pred = net(im); loss = depth_loss(torch, pred, z, mask, c); loss.backward()
    finite_grad = all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    if mask.sum().item() <= 0 or not torch.isfinite(loss) or not torch.isfinite(pred).all() or not finite_grad:
        raise RuntimeError("real depth minibatch forward/backward smoke failed")
    proof = {"status": "passed", "stage": stage, "examples": int(len(smoke_refs)),
             "input_shape": list(im.shape), "target_shape": list(z.shape), "valid_target_pixels": int(mask.sum().item()),
             "initial_loss": float(loss.detach().cpu()), "finite_gradients": bool(finite_grad),
             "parameter_count": sum(p.numel() for p in net.parameters()), "device": device,
             "normalization": "fixed input units; no target scale alignment; K-derived calibrated ray channels",
             "train_assets": len(train_records), "val_assets": len(val_records),
             "train_asset_keys": data["train_asset_keys"], "val_asset_keys": data["val_asset_keys"],
             "manifest_sha256": data["manifest_sha256"], "validity_audit": pixel_audit}
    # Short real-batch overfit sanity; no production optimizer state is created.
    if smoke:
        sanity = build_model(torch, int(c["width"]), float(c["min_depth_m"]), float(c["max_depth_m"])).to(device)
        opt = torch.optim.AdamW(sanity.parameters(), lr=float(c["learning_rate"]), weight_decay=0.0)
        start_loss = None; final_loss = None
        for i in range(8):
            opt.zero_grad(set_to_none=True); p = sanity(im,); l = depth_loss(torch, p, z, mask, c)
            if start_loss is None: start_loss = float(l.detach().cpu())
            l.backward(); torch.nn.utils.clip_grad_norm_(sanity.parameters(), 10.); opt.step()
            final_loss = float(l.detach().cpu())
        proof["overfit_one_batch"] = {"steps": 8, "initial_loss": start_loss, "final_loss": final_loss,
                                      "finite": bool(np.isfinite(start_loss) and np.isfinite(final_loss))}
        atomic_json(outdir / "cpu_smoke_proof.json", proof)
        return {"status": "smoke_passed", **proof}
    atomic_json(outdir / "preflight.json", {"status": "preflight_passed", **proof,
                                             "full_training_started": False})
    init_checkpoint = None; warmstart_sha256 = None; warmstart_path = None
    previous = {"expanded": "bootstrap", "full": "expanded"}.get(stage)
    if previous:
        p = Path(c["output_dir"]) / "artifacts" / previous / "checkpoint_best.pt"
        if not p.exists(): raise RuntimeError(f"missing required warmstart checkpoint {p}")
        warmstart_path = p; warmstart_sha256 = sha256(p)
        init_checkpoint = torch.load(p, map_location=device, weights_only=False)
        if init_checkpoint.get("val_ids") != [r["id"] for r in val_records] or init_checkpoint.get("val_asset_keys") != data["val_asset_keys"]:
            raise RuntimeError("validation IDs/assets changed across stages")
        if stage == "full" and len(train_records) <= len(init_checkpoint.get("train_ids", [])):
            raise RuntimeError("full stage must contain more eligible TRAIN assets than the expanded stage")
        net.load_state_dict(init_checkpoint["model"])
    best_path = outdir / "checkpoint_best.pt"; last_path = outdir / "checkpoint_last.pt"
    optimizer = torch.optim.AdamW(net.parameters(), lr=float(c["learning_rate"]), weight_decay=float(c["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(c["amp"] and device.startswith("cuda")))
    manifest_hash = data["manifest_sha256"]; start_epoch = 1; global_step = 0
    best_metric = float("inf"); best_epoch = 0; resume_offset = 0; examples_seen = 0; loss_sum = 0.; batch_count = 0
    if c["resume"] and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck.get("stage") != stage or ck.get("manifest_sha256") != manifest_hash: raise RuntimeError("resume checkpoint stage/manifest mismatch")
        if ck.get("training_source_sha256") != sha256(Path(__file__)) or ck.get("model_source_sha256") != sha256(HERE / "model.py"):
            raise RuntimeError("resume checkpoint source hash mismatch")
        if ck.get("val_ids") != [r["id"] for r in val_records] or ck.get("val_asset_keys") != data["val_asset_keys"]:
            raise RuntimeError("resume validation split mismatch")
        net.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck.get("sampler_epoch") or (int(ck["epoch_completed"]) + 1))
        resume_offset = int(ck.get("next_sample_offset", 0)); global_step = int(ck["optimizer_steps"])
        best_metric = float(ck["best_validation_abs_rel"]); best_epoch = int(ck["best_epoch"])
        examples_seen = int(ck.get("examples_seen", 0)); loss_sum = float(ck.get("epoch_loss_sum", 0)); batch_count = int(ck.get("epoch_batch_count", 0))
        warmstart_sha256 = ck.get("warmstart_checkpoint_sha256", warmstart_sha256)
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        if device.startswith("cuda") and ck.get("cuda_rng_states") is not None: torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng_states"]])
        np.random.set_state(ck["numpy_rng_state"]); random.setstate(ck["python_rng_state"])
    steps_per_epoch = math.ceil(len(train_refs) / int(c["batch_size"])); total_steps = steps_per_epoch * int(c["epochs"])
    warmup = max(1, int(float(c["warmup_fraction"]) * total_steps))
    hist_path = outdir / "training_status.json"
    history = json.loads(hist_path.read_text()).get("epochs", []) if hist_path.exists() else []
    status = {"status": "training", "stage": stage, "started_unix": time.time(), "manifest_sha256": manifest_hash,
              "train_asset_count": len(train_records), "val_asset_count": len(val_records),
              "train_frame_count": len(train_refs), "val_frame_count": len(val_refs),
              "val_asset_keys": data["val_asset_keys"], "epochs_requested": int(c["epochs"]),
              "batch_size": int(c["batch_size"]), "steps_per_epoch": steps_per_epoch,
              "optimizer_steps_completed": global_step, "parameter_count": sum(p.numel() for p in net.parameters()),
              "device": device, "amp_enabled": scaler.is_enabled(), "loss": "0.7 smooth-L1 log-Z + 0.3 smooth-L1 relative-Z",
              "scale_alignment": "none", "warmstart_from": previous,
              "warmstart_checkpoint": str(warmstart_path) if warmstart_path else None,
              "warmstart_checkpoint_sha256": warmstart_sha256, "validity_audit": pixel_audit,
              "validation_asset_split": "8 held-out asset keys, disjoint from TRAIN; development validation, not hidden test",
              "epochs": history,
              "checkpoint_best": str(best_path), "checkpoint_last": str(last_path)}
    atomic_json(hist_path, status)
    signal.signal(signal.SIGTERM, _signal); signal.signal(signal.SIGINT, _signal)
    start_time = time.time()
    completed_epochs = start_epoch - 1
    for epoch in range(start_epoch, int(c["epochs"]) + 1):
        t0 = time.time(); net.train(); offset = resume_offset if epoch == start_epoch else 0
        cur_loss = loss_sum if epoch == start_epoch else 0.; cur_batches = batch_count if epoch == start_epoch else 0
        cur_examples = offset
        order = epoch_order(train_refs, len(train_records), int(c["seed"]), epoch, int(c["shard_cache_size"]))
        for lo in range(offset, len(order), int(c["batch_size"])):
            if PAUSE_REQUESTED or (controls / "PAUSE").exists() or (controls / "STOP").exists():
                state = checkpoint_state(torch, net, optimizer, scaler, stage, manifest_hash, epoch-1, global_step,
                    best_metric, best_epoch, c["seed"], lo, epoch, examples_seen, cur_loss, cur_batches,
                    [r["id"] for r in val_records], data["val_asset_keys"], previous,
                    [r["id"] for r in train_records], warmstart_sha256)
                atomic_save(torch, last_path, state); status.update(status="paused", epoch_completed=epoch-1,
                    next_sample_offset=lo, optimizer_steps_completed=global_step); atomic_json(hist_path, status)
                return {"status": "paused", "stage": stage, "optimizer_steps_completed": global_step}
            batch = order[lo:lo+int(c["batch_size"])]
            im, z, m = make_batch(torch, store, train_records, batch, device, c)
            lr0 = float(c["learning_rate"])
            lr = lr0 * (global_step+1)/warmup if global_step < warmup else lr0 * 0.5 * (1 + math.cos(math.pi * min(1., (global_step-warmup)/max(total_steps-warmup, 1))))
            for pg in optimizer.param_groups: pg["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                logp = net(im); loss = depth_loss(torch, logp, z, m, c)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(net.parameters(), 10.)
            scaler.step(optimizer); scaler.update()
            lv = float(loss.detach().cpu()); cur_loss += lv; cur_batches += 1; cur_examples += len(batch); examples_seen += len(batch); global_step += 1
            if global_step % int(c["checkpoint_every_steps"]) == 0:
                state = checkpoint_state(torch, net, optimizer, scaler, stage, manifest_hash, epoch-1, global_step,
                    best_metric, best_epoch, c["seed"], lo+len(batch), epoch, examples_seen, cur_loss, cur_batches,
                    [r["id"] for r in val_records], data["val_asset_keys"], previous,
                    [r["id"] for r in train_records], warmstart_sha256)
                atomic_save(torch, last_path, state)
            if global_step % int(c["log_every_steps"]) == 0:
                status.update(epoch=epoch, optimizer_steps_completed=global_step, epoch_examples_seen=cur_examples,
                              current_loss=lv, current_lr=lr, elapsed_seconds=time.time()-start_time,
                              shard_cache_loads=store.loaded, shard_cache_evictions=store.evicted)
                atomic_json(hist_path, status)
        if epoch % int(c["validate_every"]) == 0 or epoch == int(c["epochs"]):
            vm = evaluate(torch, net, val_records, val_refs, store, device, c, int(c["batch_size"]), stage)
            atomic_json(outdir / f"validation_epoch_{epoch:03d}.json", vm)
            metric = vm["scene_balanced_abs_rel"]
            if metric < best_metric:
                best_metric = metric; best_epoch = epoch
                state = checkpoint_state(torch, net, optimizer, scaler, stage, manifest_hash, epoch, global_step,
                    best_metric, best_epoch, c["seed"], 0, None, examples_seen,
                    val_ids=[r["id"] for r in val_records], val_assets=data["val_asset_keys"], warmstart_from=previous,
                    train_ids=[r["id"] for r in train_records], warmstart_sha256=warmstart_sha256)
                atomic_save(torch, best_path, state)
        else: vm = None
        history.append({"epoch": epoch, "train_loss_mean_per_batch": cur_loss/max(cur_batches, 1),
                        "train_frames_seen": cur_examples, "optimizer_steps_cumulative": global_step,
                        "epoch_seconds": time.time()-t0,
                        "validation": {k:v for k,v in vm.items() if k != "per_asset"} if vm else None})
        state = checkpoint_state(torch, net, optimizer, scaler, stage, manifest_hash, epoch, global_step,
            best_metric, best_epoch, c["seed"], 0, None, examples_seen, val_ids=[r["id"] for r in val_records],
            val_assets=data["val_asset_keys"], warmstart_from=previous,
            train_ids=[r["id"] for r in train_records], warmstart_sha256=warmstart_sha256)
        atomic_save(torch, last_path, state)
        status.update(status="training", epoch_completed=epoch, optimizer_steps_completed=global_step,
                      examples_seen=examples_seen, best_epoch=best_epoch, best_validation_abs_rel=best_metric,
                      epochs=history, elapsed_seconds=time.time()-start_time,
                      shard_cache_loads=store.loaded, shard_cache_evictions=store.evicted)
        atomic_json(hist_path, status)
        completed_epochs = epoch
    best = torch.load(best_path, map_location=device, weights_only=False); net.load_state_dict(best["model"])
    tr = evaluate(torch, net, train_records, train_refs, store, device, c, int(c["batch_size"]), stage + "_train")
    va = evaluate(torch, net, val_records, val_refs, store, device, c, int(c["batch_size"]), stage + "_val")
    status.update(status="complete", epochs_completed=completed_epochs, best_epoch=best_epoch, best_validation_abs_rel=best_metric,
                  best_checkpoint_sha256=sha256(best_path), last_checkpoint_sha256=sha256(last_path),
        train_metrics=tr, validation_metrics=va, elapsed_seconds=time.time()-start_time,
        actual_train_asset_count=len(train_records), actual_val_asset_count=len(val_records),
        train_ids=[r["id"] for r in train_records], val_ids=[r["id"] for r in val_records],
                  examples_seen=examples_seen,
                  warmstart_checkpoint_sha256=warmstart_sha256,
                  validity_audit=pixel_audit,
                  source_hashes={"training_sha256": sha256(Path(__file__)), "model_sha256": sha256(HERE/"model.py"),
                                 "manifest_sha256": manifest_hash},
                  split_policy="asset-disjoint training and fixed 8-asset VAL; global metric scale retained")
    atomic_json(hist_path, status)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume-check", action="store_true")
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    args = ap.parse_args()
    if args.resume_check:
        proof = resume_check(args.config, args.stage)
        print(json.dumps({"resume_check": proof["status"], "exact_weights": proof["exact_weights"],
                          "exact_optimizer_state": proof["exact_optimizer_state"]}, indent=2))
        if not args.smoke: return
    result = train(args.config, args.stage, args.smoke, args.device)
    print(json.dumps({k: result.get(k) for k in ("status", "stage", "train_asset_count", "val_asset_count",
                                                  "optimizer_steps_completed", "parameter_count", "device")}, indent=2))
    if result.get("status") == "paused": raise SystemExit(75)


if __name__ == "__main__":
    main()
