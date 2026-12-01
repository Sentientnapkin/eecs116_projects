#!/usr/bin/env python3
"""Full-corpus, flight-sharded translation training stage.

This module intentionally owns no data construction, orchestration, or GPU lock.
It consumes the immutable manifest produced by the data stage and checkpoints
all state needed to resume an actual full-epoch run.
"""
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
from typing import Any

import numpy as np

try:
    from .training_model import (build_model, derotation_grid, geometry_self_test,
                                 integrate_body_rotation)
except ImportError:
    from training_model import (build_model, derotation_grid, geometry_self_test,
                                integrate_body_rotation)


HERE = Path(__file__).resolve().parent
PILOT_ROOT = HERE.parent / "stage2_translation_pilot"
SEED = 116
HEIGHT, WIDTH = 48, 64
STOP_REQUESTED = False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_torch_save(torch, path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _signal_handler(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def load_config(config: str | Path | dict) -> tuple[dict, Path]:
    if isinstance(config, dict):
        c = dict(config)
        cp = Path(c.get("_config_path", HERE / "training_config.json")).resolve()
    else:
        cp = Path(config).resolve()
        c = json.loads(cp.read_text())
    if "training" in c:
        root_config = c
        c = {**root_config["training"], "control_dir": root_config.get("control_dir", str(cp.parent)),
             "data_root": str(cp.parent), "output_dir": str(cp.parent / "artifacts")}
    base = cp.parent
    def resolve(k, default):
        p = Path(c.get(k, default))
        return p if p.is_absolute() else (base / p).resolve()
    c["config_path"] = str(cp)
    c["data_root"] = str(resolve("data_root", "data"))
    c["output_dir"] = str(resolve("output_dir", "artifacts"))
    c.setdefault("epochs", 200); c.setdefault("batch_size", 256)
    c.setdefault("learning_rate", 1e-3); c.setdefault("weight_decay", 1e-4)
    c.setdefault("seed", SEED); c.setdefault("device", "cuda")
    c.setdefault("gpu_index", 7); c.setdefault("workers", 4)
    c.setdefault("shard_cache_size", 8); c.setdefault("validate_every", 1)
    c.setdefault("early_stopping", False); c.setdefault("checkpoint_every_steps", 1000)
    c.setdefault("log_every_steps", 100); c.setdefault("model", "gyro_spatial")
    c.setdefault("amp", True); c.setdefault("resume", True)
    c.setdefault("control_dir", c["output_dir"])
    c.setdefault("image_size", [WIDTH, HEIGHT])
    c.setdefault("learning_rate_schedule", "5pct_warmup_cosine")
    if c["model"] != "gyro_spatial":
        raise ValueError("fixed supported model is gyro_spatial")
    if c["image_size"] != [WIDTH, HEIGHT]:
        raise ValueError("this fixed training stage uses 64x48 input images")
    return c, cp


def read_manifest(root: Path, split: str, manifest_path: Path | None = None):
    """Read full-data split list; pilot compatibility is isolated to smoke mode."""
    path = manifest_path or root / "data_manifest.json"
    m = json.loads(path.read_text())
    candidates = m.get("data_shards", {}).get(split, m.get(split))
    if candidates is None and isinstance(m.get("splits"), dict):
        candidates = m["splits"].get(split)
    if candidates is None:
        raise ValueError(f"manifest has no {split!r} shard list: {path}")
    out = []
    for item in candidates:
        if isinstance(item, str):
            p = Path(item); fid = p.stem
        elif isinstance(item, dict):
            fid = str(item.get("id", item.get("flight_id", "")))
            raw = item.get("path", item.get("shard", item.get("shard_path")))
            if raw is None:
                raw = f"{split}/{fid}.npz"
            p = Path(raw)
        else:
            raise ValueError(f"unsupported manifest record {item!r}")
        if not p.is_absolute(): p = root / p
        p = p.resolve()
        if not fid: fid = p.stem
        out.append({"id": fid, "path": p, "setting_class": item.get("setting_class") if isinstance(item, dict) else None, "sha256": item.get("sha256") if isinstance(item,dict) else None})
    return m, path, out


class ShardStore:
    """Bounded least-recently-used flight NPZ cache."""
    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity)); self.cache = collections.OrderedDict()
        self.loads = 0; self.evictions = 0; self.verified = set()

    def get(self, rec: dict) -> dict:
        key = str(rec["path"])
        if key in self.cache:
            self.cache.move_to_end(key); return self.cache[key]
        if rec.get("sha256") and key not in self.verified:
            if sha256(Path(key)) != rec["sha256"]: raise RuntimeError(f"shard hash mismatch: {key}")
            self.verified.add(key)
        with np.load(key, allow_pickle=False) as z:
            arr = {k: z[k].copy() for k in z.files}
        sid = str(arr.get("source_id", np.array(rec["id"])).item())
        if sid != rec["id"]: raise RuntimeError(f"shard source_id mismatch: {sid} != {rec['id']}")
        n = len(arr["input_duration_s"])
        required = ("images0", "input_frame_index_a", "input_frame_index_b", "input_duration_s",
                    "input_horizon_frames", "input_imu_summary_mean_std", "input_imu_offsets",
                    "input_imu_timestamps_s", "input_imu_values_body_si", "label_gt_body_displacement_m",
                    "calibration_K_128", "calibration_T_body_camera")
        missing = [x for x in required if x not in arr]
        if missing: raise RuntimeError(f"{rec['id']}: missing fields {missing}")
        if arr["images0"].shape[1:] != (96, 128): raise RuntimeError(f"{rec['id']}: image grid mismatch")
        if arr["label_gt_body_displacement_m"].shape != (n, 3): raise RuntimeError(f"{rec['id']}: target shape mismatch")
        if arr["input_imu_summary_mean_std"].shape != (n, 12): raise RuntimeError(f"{rec['id']}: IMU summary shape mismatch")
        if not np.isfinite(arr["input_imu_summary_mean_std"]).all() or not np.isfinite(arr["label_gt_body_displacement_m"]).all():
            raise RuntimeError(f"{rec['id']}: nonfinite summary or target")
        arr["id"] = rec["id"]; arr["setting_class"] = rec.get("setting_class")
        self.cache[key] = arr; self.loads += 1
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False); self.evictions += 1
        return arr


def base_features(a: dict, j: int) -> np.ndarray:
    """12 causal IMU summary + duration + exact horizon + normalized intrinsics."""
    K = np.asarray(a["calibration_K_128"], dtype=np.float32)
    if K.shape == (4,):
        fx,fy,cx,cy=K;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float32)
    if K.shape != (3, 3): raise ValueError(f"expected K(3,3) or [fx,fy,cx,cy], received {K.shape}")
    intr = np.array([K[0, 0] / 128., K[1, 1] / 96., K[0, 2] / 128., K[1, 2] / 96.], dtype=np.float32)
    h = int(a["input_horizon_frames"][j])
    if h not in (5, 10): raise ValueError(f"unsupported horizon {h}")
    return np.r_[a["input_imu_summary_mean_std"][j], a["input_duration_s"][j],
                 float(h == 5), float(h == 10), intr].astype(np.float32)


def train_normalization(train_records: list, store: ShardStore, chunk_rows: int = 16384) -> dict:
    """Fit auxiliary and target scaling on TRAIN only, streaming one shard at a time."""
    sx = np.zeros(19, np.float64); sx2 = np.zeros(19, np.float64)
    sy = np.zeros(3, np.float64); sy2 = np.zeros(3, np.float64); n = 0
    for rec in train_records:
        a = store.get(rec); m = len(a["input_duration_s"])
        for lo in range(0, m, chunk_rows):
            hi = min(m, lo + chunk_rows); ids = range(lo, hi)
            x = np.stack([base_features(a, j) for j in ids]).astype(np.float64)
            y = a["label_gt_body_displacement_m"][lo:hi].astype(np.float64)
            sx += x.sum(0); sx2 += (x*x).sum(0); sy += y.sum(0); sy2 += (y*y).sum(0); n += len(x)
    if not n: raise ValueError("empty training set")
    mx, my = sx/n, sy/n
    dx = np.sqrt(np.maximum(sx2/n - mx*mx, 1e-12)); dy = np.sqrt(np.maximum(sy2/n - my*my, 1e-8))
    dx[dx < 1e-6] = 1.; dy[dy < 1e-4] = 1.
    return {"count": n, "aux_mean": mx.astype(np.float32), "aux_std": dx.astype(np.float32),
            "label_mean": my.astype(np.float32), "label_std": dy.astype(np.float32)}


def resize_intrinsics(K: np.ndarray) -> np.ndarray:
    """Apply OpenCV/align_corners=False half-pixel transform exactly once."""
    K = np.asarray(K, dtype=np.float64).copy()
    if K.shape==(4,):
        fx,fy,cx,cy=K;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],dtype=np.float64)
    K[0, 0] *= .5; K[1, 1] *= .5
    K[0, 2] = (K[0, 2] + .5) * .5 - .5
    K[1, 2] = (K[1, 2] + .5) * .5 - .5
    return K


def make_batch(torch, store: ShardStore, records: list, refs: np.ndarray,
               norm: dict, device: str, use_amp: bool = False):
    import torch.nn.functional as F
    image_a, image_b, rotations, calibrations, aux, targets = [], [], [], [], [], []
    for fi, j0 in refs:
        j = int(j0); rec = records[int(fi)]; a = store.get(rec)
        ia, ib = int(a["input_frame_index_a"][j]), int(a["input_frame_index_b"][j])
        prefix = a.get("input_gyro_prefix_rotation_body")
        if prefix is not None:
            Rb01 = prefix[ia].T @ prefix[ib]
        else:
            if getattr(store, "require_gyro_prefix", False):
                raise RuntimeError(f"{rec['id']}: full-training shard lacks sensor gyro prefix")
            lo, hi = map(int, a["input_imu_offsets"][j:j+2])
            Rb01 = integrate_body_rotation(a["input_imu_timestamps_s"][lo:hi], a["input_imu_values_body_si"][lo:hi,3:6])
        K = resize_intrinsics(a["calibration_K_128"])
        Rbc = a["calibration_T_body_camera"][:3,:3]
        rotations.append(Rbc.T @ Rb01 @ Rbc)
        calibrations.append([K[0,0],K[1,1],K[0,2],K[1,2]])
        image_a.append(a["images0"][ia]); image_b.append(a["images0"][ib])
        aux.append((base_features(a,j)-norm["aux_mean"])/norm["aux_std"])
        targets.append((a["label_gt_body_displacement_m"][j]-norm["label_mean"])/norm["label_std"])
    ia_t = torch.from_numpy(np.asarray(image_a,np.uint8)[:,None]).to(device=device,dtype=torch.float32)/255.
    ib_t = torch.from_numpy(np.asarray(image_b,np.uint8)[:,None]).to(device=device,dtype=torch.float32)/255.
    ia_t = F.interpolate(ia_t,size=(HEIGHT,WIDTH),mode="bilinear",align_corners=False)
    ib_t = F.interpolate(ib_t,size=(HEIGHT,WIDTH),mode="bilinear",align_corners=False)
    cal = torch.as_tensor(np.asarray(calibrations,np.float32),device=device)
    rot = torch.as_tensor(np.asarray(rotations,np.float32),device=device)
    yy,xx = torch.meshgrid(torch.arange(HEIGHT,device=device,dtype=torch.float32),torch.arange(WIDTH,device=device,dtype=torch.float32),indexing="ij")
    fx,fy,cx,cy = (cal[:,i,None,None] for i in range(4))
    rayx=(xx[None]-cx)/fx; rayy=(yy[None]-cy)/fy
    rays=torch.stack((rayx,rayy,torch.ones_like(rayx)),dim=1)
    source=torch.bmm(rot.transpose(1,2),rays.flatten(2)).reshape(-1,3,HEIGHT,WIDTH)
    z=source[:,2]; safe=z.clamp_min(1e-8)
    sx=fx*source[:,0]/safe+cx; sy=fy*source[:,1]/safe+cy
    valid=(z>1e-8)&(sx>=0)&(sx<=WIDTH-1)&(sy>=0)&(sy<=HEIGHT-1)
    grid=torch.stack((2*sx/(WIDTH-1)-1,2*sy/(HEIGHT-1)-1),dim=-1)
    grid=torch.nan_to_num(grid,nan=2.,posinf=2.,neginf=-2.)
    warped=F.grid_sample(ib_t,grid,mode="bilinear",padding_mode="zeros",align_corners=True)
    # Match brightness-robust preprocessing without discarding spatial geometry.
    ia_t=(ia_t-ia_t.mean(dim=(2,3),keepdim=True))/(ia_t.std(dim=(2,3),keepdim=True,unbiased=False)+5./255.)
    mask=valid[:,None].to(ia_t.dtype)
    count=mask.sum(dim=(2,3),keepdim=True).clamp_min(1.)
    wm=(warped*mask).sum(dim=(2,3),keepdim=True)/count
    wv=(((warped-wm)*mask).square().sum(dim=(2,3),keepdim=True)/count).sqrt()
    warped=(warped-wm)/(wv+5./255.)*mask
    packed=torch.cat((ia_t,warped,mask,rayx[:,None],rayy[:,None]),dim=1)
    return packed,torch.as_tensor(np.asarray(aux,np.float32),device=device),torch.as_tensor(np.asarray(targets,np.float32),device=device)


def epoch_order(refs, flight_count, seed, epoch, block_flights=8):
    """Every row exactly once, shuffled within small flight blocks for bounded I/O."""
    rng=np.random.default_rng(seed+epoch*10007)
    counts=np.bincount(refs[:,0],minlength=flight_count)
    starts=np.r_[0,np.cumsum(counts)]
    flight_order=rng.permutation(flight_count)
    blocks=[]
    for lo in range(0,flight_count,block_flights):
        block=np.concatenate([refs[starts[fi]:starts[fi+1]] for fi in flight_order[lo:lo+block_flights]])
        rng.shuffle(block); blocks.append(block)
    return np.concatenate(blocks,axis=0)


def reference_order(records: list, split: str, seed: int, epoch: int | None = None) -> np.ndarray:
    """Materialize integer row references only; never keeps flight arrays in RAM."""
    refs = []
    for fi, rec in enumerate(records):
        with np.load(rec["path"], allow_pickle=False) as z:
            n = len(z["input_duration_s"])
        refs.extend((fi, j) for j in range(n))
    out = np.asarray(refs, dtype=np.int32)
    if epoch is not None:
        rng = np.random.default_rng(seed + epoch * 10007)
        # Shuffle each flight locally and then shuffle the chunks. This retains
        # all examples once per epoch while avoiding thousands of random shard reads.
        chunks = []
        for fi in range(len(records)):
            ix = np.flatnonzero(out[:, 0] == fi)
            q = out[ix].copy(); rng.shuffle(q)
            for lo in range(0, len(q), 256): chunks.append(q[lo:lo+256])
        rng.shuffle(chunks)
        out = np.concatenate(chunks, axis=0)
    return out


def metrics_for_predictions(records: list, refs: np.ndarray, pred: np.ndarray,
                            truth: np.ndarray, split: str) -> dict:
    per_flight = {}
    for fi, rec in enumerate(records):
        ix = np.flatnonzero(refs[:, 0] == fi)
        if not len(ix): continue
        P, Y = pred[ix], truth[ix]
        err = P - Y; norms = np.linalg.norm(err, axis=1)
        horizon = np.empty(len(ix), dtype=np.int16)
        with np.load(rec["path"], allow_pickle=False) as z:
            horizon[:] = z["input_horizon_frames"][refs[ix, 1]]
        e5 = norms[horizon == 5]; e10 = norms[horizon == 10]
        ordered = np.argsort(refs[ix, 1]); residual = norms[ordered]
        lag = float(np.corrcoef(residual[:-1], residual[1:])[0, 1]) if len(residual) > 2 and np.std(residual[:-1]) > 0 and np.std(residual[1:]) > 0 else None
        per_flight[rec["id"]] = {"setting_class": rec.get("setting_class"), "examples": int(len(ix)),
            "body_displacement_error_norm_mean_m": float(norms.mean()),
            "body_displacement_error_norm_median_m": float(np.median(norms)),
            "body_displacement_error_norm_p90_m": float(np.quantile(norms, .9)),
            "K5_error_norm_mean_m": float(e5.mean()) if len(e5) else None,
            "K10_error_norm_mean_m": float(e10.mean()) if len(e10) else None,
            "axis_mae_m": np.abs(err).mean(0).tolist(),
            "persistent_bias_body_xyz_m": err.mean(0).tolist(),
            "residual_norm_lag1_autocorrelation": lag}
    flights = list(per_flight.values())
    def fw(key):
        vals = [f[key] for f in flights if f[key] is not None]
        return float(np.mean(vals)) if vals else None
    norms = np.linalg.norm(pred-truth, axis=1)
    return {"split": split, "flight_count": len(flights), "example_count": int(len(refs)),
        "flight_weighted_error_norm_mean_m": fw("body_displacement_error_norm_mean_m"),
        "flight_weighted_K5_error_norm_mean_m": fw("K5_error_norm_mean_m"),
        "flight_weighted_K10_error_norm_mean_m": fw("K10_error_norm_mean_m"),
        "flight_weighted_axis_mae_m": np.mean([f["axis_mae_m"] for f in flights], axis=0).tolist() if flights else None,
        "flight_weighted_persistent_bias_body_xyz_m": np.mean([f["persistent_bias_body_xyz_m"] for f in flights], axis=0).tolist() if flights else None,
        "flight_weighted_lag1_residual_norm_autocorrelation": fw("residual_norm_lag1_autocorrelation"),
        "pooled_error_norm_percentiles_m": {str(q): float(np.quantile(norms, q)) for q in (.5, .9, .95, .99)},
        "uncertainty_calibration": "not applicable; deterministic robust mean head",
        "per_flight": per_flight}


def evaluate(torch, model, records, refs, store, norm, device, batch_size, split):
    model.eval(); pp = []; yy = []
    with torch.no_grad():
        for lo in range(0, len(refs), batch_size):
            rb = refs[lo:lo+batch_size]
            x, aux, y = make_batch(torch, store, records, rb, norm, device)
            with torch.autocast(device_type="cuda", enabled=(device.startswith("cuda") and False)):
                z = model(x, aux)
            p = z.cpu().numpy() * norm["label_std"] + norm["label_mean"]
            yt = y.cpu().numpy() * norm["label_std"] + norm["label_mean"]
            pp.append(p); yy.append(yt)
    return metrics_for_predictions(records, refs, np.concatenate(pp), np.concatenate(yy), split)


def _torch_state(torch, model, optimizer, scaler, epoch, steps, best_metric, best_epoch,
                 norm, manifest_hash, seed, rng_np, rng_py, sampler_epoch=None, next_offset=0, examples_seen=0, epoch_loss_sum=0., epoch_batches=0):
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "epoch_completed": epoch, "optimizer_steps": steps, "best_validation_metric_m": best_metric,
        "best_epoch": best_epoch, "normalization": norm, "manifest_sha256": manifest_hash,
        "seed": seed, "sampler_epoch": sampler_epoch, "next_sample_offset": next_offset,
        "examples_seen_total": examples_seen, "epoch_loss_sum": epoch_loss_sum, "epoch_batches": epoch_batches,
        "training_source_sha256": sha256(Path(__file__)), "model_source_sha256": sha256(HERE/"training_model.py"),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": rng_np.bit_generator.state, "python_rng_state": rng_py.getstate()}


def train(config: str | Path | dict, smoke: bool = False, device_override: str | None = None) -> dict:
    c, _ = load_config(config)
    if device_override: c["device"] = device_override
    if smoke:
        c["epochs"] = 1; c["batch_size"] = min(int(c["batch_size"]), 8); c["device"] = device_override or "cpu"
    import torch
    torch.set_num_threads(max(1, min(int(c.get("workers", 4)), 4)))
    torch.manual_seed(int(c["seed"])); np.random.seed(int(c["seed"])); random.seed(int(c["seed"]))
    rng_np = np.random.default_rng(int(c["seed"])); rng_py = random.Random(int(c["seed"]))
    if c["device"] == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
        if torch.cuda.device_count() != 1: raise RuntimeError("root launcher must expose GPU 7 as the sole visible CUDA device")
        device = "cuda:0"
    elif c["device"] == "auto": device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else: device = "cpu"
    data_root = Path(c["data_root"])
    if smoke and not (data_root/"data_manifest.json").exists():
        manifest_path=PILOT_ROOT/"fixed_manifest.json"
        manifest=json.loads(manifest_path.read_text())
        train_records=[{"id":r["id"],"path":PILOT_ROOT/"data"/f"train_{r['id']}.npz","setting_class":r.get("setting_class")} for r in manifest["train"][:2]]
        val_records=[{"id":r["id"],"path":PILOT_ROOT/"data"/f"val_{r['id']}.npz","setting_class":r.get("setting_class")} for r in manifest["val"][:2]]
    else:
        manifest,manifest_path,train_records=read_manifest(data_root,"train")
        _,_,val_records=read_manifest(data_root,"val",manifest_path)
        if smoke:train_records,val_records=train_records[:2],val_records[:2]
        else:
            # This isolated intermediate copy intentionally accepts only the
            # previously frozen balanced pilot membership, never full data.
            frozen=json.loads((HERE.parent/"stage2_translation_pilot"/"fixed_manifest.json").read_text())
            expected_train={str(r["id"]) for r in frozen["train"]}
            expected_val={str(r["id"]) for r in frozen["val"]}
            actual_train={str(r["id"]) for r in train_records}
            actual_val={str(r["id"]) for r in val_records}
            if (manifest.get("built_subset") or len(train_records)!=96 or len(val_records)!=24
                or actual_train!=expected_train or actual_val!=expected_val or actual_train & actual_val):
                raise RuntimeError("Intermediate training requires exact frozen 96 TRAIN / 24 VAL pilot membership")
    if not train_records or not val_records: raise ValueError("training/validation manifest split empty")
    outdir = Path(c["output_dir"]); outdir.mkdir(parents=True, exist_ok=True)
    controls = Path(c["control_dir"]); controls.mkdir(parents=True, exist_ok=True)
    atomic_json(outdir / "preflight.json", {"status": "preflight_running", "config": c,
        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path) if manifest_path.exists() else None,
        "geometry_check": geometry_self_test(), "train_flights": len(train_records), "val_flights": len(val_records),
        "device": device, "full_training_started": False,
        "training_scope":"balanced_96_train_24_val_intermediate_subset"})
    store = ShardStore(c["shard_cache_size"])
    store.require_gyro_prefix = not smoke
    norm = train_normalization(train_records, store)
    if smoke:
        refs = reference_order(train_records, "train", int(c["seed"]))[:int(c["batch_size"])]
    else:
        refs = reference_order(train_records, "train", int(c["seed"]))[:int(c["batch_size"])]
    x, aux, y = make_batch(torch, store, train_records, refs[:min(len(refs), int(c["batch_size"]))], norm, device)
    net = build_model(torch).to(device)
    pred = net(x, aux); loss = torch.nn.functional.smooth_l1_loss(pred, y); loss.backward()
    if not torch.isfinite(loss) or not torch.isfinite(pred).all() or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
        raise RuntimeError("CPU/GPU real-batch forward/backward smoke failed")
    smoke_proof = {"status": "passed", "examples": int(len(y)), "image_tensor_shape": list(x.shape),
        "aux_shape": list(aux.shape), "target_shape": list(y.shape), "finite_loss": float(loss.detach().cpu()),
        "finite_gradients": True, "parameter_count": sum(p.numel() for p in net.parameters()),
        "geometry_check": geometry_self_test(), "train_only_normalization_count": norm["count"],
        "shard_cache_capacity": store.capacity, "device": device}
    atomic_json(outdir / "cpu_smoke_proof.json", smoke_proof)
    pre = {"status": "smoke_passed" if smoke else "preflight_passed", "config": c,
        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path) if manifest_path.exists() else None,
        "train_flights": len(train_records), "val_flights": len(val_records), "normalization_train_examples": norm["count"],
        "real_minibatch_smoke": smoke_proof, "full_training_started": False,
        "training_scope":"balanced_96_train_24_val_intermediate_subset"}
    atomic_json(outdir / "preflight.json", pre)
    if smoke:
        # Explicit bounded CPU smoke: no optimizer epoch, checkpoint, or evaluation run.
        return pre

    all_train_refs = reference_order(train_records, "train", int(c["seed"]))
    all_val_refs = reference_order(val_records, "val", int(c["seed"]))
    steps_per_epoch = math.ceil(len(all_train_refs) / int(c["batch_size"]))
    total_steps = steps_per_epoch * int(c["epochs"])
    warmup_steps = max(1, int(.05 * total_steps)); optimizer = torch.optim.AdamW(net.parameters(), lr=float(c["learning_rate"]), weight_decay=float(c["weight_decay"]))
    use_amp = bool(c["amp"] and device.startswith("cuda")); scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch = 1; steps = 0; best_metric = float("inf"); best_epoch = 0
    resume_offset=0; resume_examples=0; resume_loss_sum=0.; resume_batches=0
    manifest_hash = sha256(manifest_path)
    last_path = outdir / "checkpoint_last.pt"; best_path = outdir / "checkpoint_best.pt"
    if c["resume"] and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["manifest_sha256"] != manifest_hash: raise RuntimeError("resume checkpoint manifest hash mismatch")
        net.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        if ck.get("training_source_sha256") != sha256(Path(__file__)) or ck.get("model_source_sha256") != sha256(HERE/"training_model.py"):
            raise RuntimeError("Resume source/model changed; explicit migration required")
        start_epoch = int(ck.get("sampler_epoch") or (int(ck["epoch_completed"])+1)); steps = int(ck["optimizer_steps"])
        resume_offset=int(ck.get("next_sample_offset",0)); resume_examples=int(ck.get("examples_seen_total",0))
        resume_loss_sum=float(ck.get("epoch_loss_sum",0.)); resume_batches=int(ck.get("epoch_batches",0))
        best_metric = float(ck["best_validation_metric_m"]); best_epoch = int(ck["best_epoch"])
        norm = ck["normalization"]; torch.set_rng_state(ck["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng_states") is not None: torch.cuda.set_rng_state_all([x.cpu() for x in ck["cuda_rng_states"]])
        rng_np.bit_generator.state = ck["numpy_rng_state"]; rng_py.setstate(ck["python_rng_state"])
    signal.signal(signal.SIGTERM, _signal_handler); signal.signal(signal.SIGINT, _signal_handler)
    curve = json.loads((outdir/"training_status.json").read_text()).get("epochs",[]) if (outdir/"training_status.json").exists() else []
    run_started = time.time(); examples_seen = resume_examples
    status = {"status": "training", "training_scope":"balanced_96_train_24_val_intermediate_subset", "started_unix": run_started, "manifest_sha256": manifest_hash,
        "train_examples_per_epoch": len(all_train_refs), "val_examples": len(all_val_refs),
        "train_flights": len(train_records), "val_flights": len(val_records), "epochs_requested": int(c["epochs"]),
        "batch_size": int(c["batch_size"]), "steps_per_epoch": steps_per_epoch, "optimizer_steps_completed": steps,
        "model_parameter_count": sum(p.numel() for p in net.parameters()), "device": device,
        "amp_enabled": use_amp, "normalization_fitted_on": "train only", "uncertainty_head": False,
        "checkpoint_best": str(best_path), "checkpoint_last": str(last_path), "epochs": curve}
    atomic_json(outdir / "training_status.json", status)
    for epoch in range(start_epoch, int(c["epochs"]) + 1):
        epoch_started=time.time(); net.train()
        start_offset=resume_offset if epoch==start_epoch else 0
        loss_sum=resume_loss_sum if epoch==start_epoch else 0.
        batch_count=resume_batches if epoch==start_epoch else 0
        epoch_seen=start_offset
        batches=epoch_order(all_train_refs,len(train_records),int(c["seed"]),epoch,int(c["shard_cache_size"]))
        for lo in range(start_offset,len(batches),int(c["batch_size"])):
            if STOP_REQUESTED or (controls/"STOP").exists() or (controls/"PAUSE").exists():
                ck=_torch_state(torch,net,optimizer,scaler,epoch-1,steps,best_metric,best_epoch,norm,manifest_hash,c["seed"],rng_np,rng_py,epoch,lo,examples_seen,loss_sum,batch_count)
                atomic_torch_save(torch,last_path,ck);status.update(status="paused",epoch_completed=epoch-1,optimizer_steps_completed=steps,next_sample_offset=lo)
                atomic_json(outdir/"training_status.json",status);return status
            rb = batches[lo:lo+int(c["batch_size"])]
            x, aux, y = make_batch(torch, store, train_records, rb, norm, device)
            lr0 = float(c["learning_rate"])
            lr = lr0 * (steps + 1) / warmup_steps if steps < warmup_steps else lr0 * .5 * (1 + math.cos(math.pi * min(1., (steps-warmup_steps)/max(1,total_steps-warmup_steps))))
            for pg in optimizer.param_groups: pg["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                z = net(x, aux); loss = torch.nn.functional.smooth_l1_loss(z, y)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(net.parameters(), 10.)
            scaler.step(optimizer); scaler.update()
            current_loss=float(loss.detach().cpu()); loss_sum+=current_loss; batch_count+=1
            epoch_seen += len(rb); examples_seen += len(rb); steps += 1
            if steps % int(c["checkpoint_every_steps"]) == 0:
                ck = _torch_state(torch, net, optimizer, scaler, epoch-1, steps, best_metric, best_epoch, norm, manifest_hash, c["seed"], rng_np, rng_py,epoch,lo+len(rb),examples_seen,loss_sum,batch_count)
                atomic_torch_save(torch, last_path, ck)
            if steps % int(c["log_every_steps"]) == 0:
                status.update(epoch=epoch, optimizer_steps_completed=steps, examples_seen_total=examples_seen,
                              epoch_examples_seen=epoch_seen, current_loss=current_loss, current_lr=lr,
                              shard_cache_loads=store.loads, shard_cache_evictions=store.evictions,
                              elapsed_seconds=time.time()-run_started)
                atomic_json(outdir / "training_status.json", status)
        val_metrics = None
        if epoch % int(c["validate_every"]) == 0 or epoch == int(c["epochs"]):
            val_metrics = evaluate(torch, net, val_records, all_val_refs, store, norm, device, int(c["batch_size"]), "validation")
            atomic_json(outdir/f"validation_epoch_{epoch:03d}.json",val_metrics)
            metric = val_metrics["flight_weighted_error_norm_mean_m"]
            if metric < best_metric:
                best_metric = metric; best_epoch = epoch
                ck = _torch_state(torch, net, optimizer, scaler, epoch, steps, best_metric, best_epoch, norm, manifest_hash, c["seed"], rng_np, rng_py,None,0,examples_seen)
                atomic_torch_save(torch, best_path, ck)
            if c["early_stopping"] and epoch - best_epoch >= int(c.get("early_stopping_patience", 20)):
                status["early_stopping_triggered"] = True
        curve.append({"epoch": epoch, "train_smooth_l1_normalized_mean": float(loss_sum/max(batch_count,1)),
                      "train_examples_seen": epoch_seen, "optimizer_steps_cumulative": steps,
                      "epoch_seconds": time.time()-epoch_started, "validation": {k:v for k,v in val_metrics.items() if k!="per_flight"} if val_metrics else None})
        ck = _torch_state(torch, net, optimizer, scaler, epoch, steps, best_metric, best_epoch, norm, manifest_hash, c["seed"], rng_np, rng_py,None,0,examples_seen)
        atomic_torch_save(torch, last_path, ck)
        status.update(epoch_completed=epoch, optimizer_steps_completed=steps, examples_seen_total=examples_seen,
                      best_epoch=best_epoch, best_validation_metric_m=best_metric, epochs=curve,
                      epoch_examples_seen=epoch_seen, elapsed_seconds=time.time()-run_started,
                      shard_cache_loads=store.loads, shard_cache_evictions=store.evictions)
        atomic_json(outdir / "training_status.json", status)
        if status.get("early_stopping_triggered"): break
    # Final reports use the immutable best validation checkpoint.
    best = torch.load(best_path, map_location=device, weights_only=False); net.load_state_dict(best["model"])
    train_eval_refs = reference_order(train_records, "train", int(c["seed"]))
    train_metrics = evaluate(torch, net, train_records, train_eval_refs, store, norm, device, int(c["batch_size"]), "train")
    val_metrics = evaluate(torch, net, val_records, all_val_refs, store, norm, device, int(c["batch_size"]), "validation")
    status.update(status="training_complete", best_epoch=best_epoch, best_validation_metric_m=best_metric,
        best_checkpoint_sha256=sha256(best_path), last_checkpoint_sha256=sha256(last_path),
        elapsed_seconds=time.time()-run_started, examples_seen_total=examples_seen,
        train_metrics=train_metrics, validation_metrics=val_metrics,
        split_policy="all 96 frozen pilot train flights exactly once per completed epoch; held-out 24 pilot val flights only; subset, no unseen-scene claim",
        label="finite GT body displacement at K5/K10, target-only",
        source_hashes={"training_script_sha256": sha256(Path(__file__)),
                       "model_script_sha256": sha256(Path(__file__).with_name("training_model.py")),
                       "manifest_sha256": manifest_hash})
    atomic_json(outdir / "training_status.json", status)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON configuration owned by orchestrator")
    ap.add_argument("--smoke", action="store_true", help="bounded real-batch smoke only; never trains an epoch")
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    args = ap.parse_args()
    result = train(args.config, smoke=args.smoke, device_override=args.device)
    if result.get("status")=="paused": raise SystemExit(75)
    print(json.dumps({k: result.get(k) for k in ("status", "train_flights", "val_flights", "device", "full_training_started", "optimizer_steps_completed")}, indent=2))


if __name__ == "__main__":
    main()
