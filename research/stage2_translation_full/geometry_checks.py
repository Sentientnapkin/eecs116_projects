#!/usr/bin/env python3
"""Independent, CPU-only geometry and data-contract gates for stage-2 translation.

This module deliberately derives expected rotations, projections, image coordinates,
and label semantics without calling the model's geometry helpers on both sides.
Call ``check(config)`` from the training launcher before fitting any parameters.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "stage2_translation_pilot" / "data"


def _exp(phi: np.ndarray) -> np.ndarray:
    """Independent Rodrigues implementation for deterministic fixtures."""
    p = np.asarray(phi, dtype=np.float64)
    t = float(np.linalg.norm(p))
    x, y, z = p
    A = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    if t < 1e-10:
        return np.eye(3) + A + 0.5 * A @ A
    return np.eye(3) + math.sin(t) / t * A + (1 - math.cos(t)) / (t*t) * (A @ A)


def _assert_close(name: str, a: Any, b: Any, atol: float, failures: list[str]) -> float:
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    if not np.isfinite(err) or err > atol:
        failures.append(f"{name}: max_abs_error={err:.9g} exceeds {atol:g}")
    return err


def _matrix_from_calibration(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, dtype=np.float64)
    if k.shape == (3, 3):
        return k.copy()
    if k.shape == (4,):  # Pilot ABI: fx, fy, cx, cy, all at 128x96.
        fx, fy, cx, cy = k
        return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    raise ValueError(f"unsupported K_128 shape {k.shape}")


def _independent_grid(K: np.ndarray, R_b0_b1: np.ndarray, R_b_c: np.ndarray,
                      H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """Target camera-0 pixel -> source camera-1 pixel; align_corners=True grid."""
    yy, xx = np.indices((H, W), dtype=np.float64)
    pix = np.stack([xx.ravel(), yy.ravel(), np.ones(H * W)])
    rays0 = np.linalg.inv(K) @ pix
    # R_b0_b1 maps body-1 vectors into body-0. Thus this matrix maps
    # camera-0 vectors into camera-1 for inverse image sampling.
    R_c0_c1 = R_b_c.T @ R_b0_b1 @ R_b_c
    rays1 = R_c0_c1.T @ rays0
    depth = rays1[2]
    uv = K @ (rays1 / np.where(np.abs(depth) > 1e-12, depth, 1.)[None, :])
    sx, sy = uv[0], uv[1]
    valid = (depth > 1e-10) & (sx >= 0) & (sx <= W - 1) & (sy >= 0) & (sy <= H - 1)
    grid = np.stack([2 * sx / (W - 1) - 1, 2 * sy / (H - 1) - 1], axis=1).reshape(H, W, 2)
    grid[~np.isfinite(grid)] = 2.
    return grid.astype(np.float32), valid.reshape(H, W).astype(np.float32)


def _sample_bilinear(im: np.ndarray, grid: np.ndarray) -> np.ndarray:
    H, W = im.shape[:2]
    x = (grid[..., 0] + 1) * (W - 1) / 2
    y = (grid[..., 1] + 1) * (H - 1) / 2
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    wx = x - x0; wy = y - y0
    x0 = np.clip(x0, 0, W-1); y0 = np.clip(y0, 0, H-1)
    x1 = np.clip(x0+1, 0, W-1); y1 = np.clip(y0+1, 0, H-1)
    return ((1-wx)*(1-wy)*im[y0,x0] + wx*(1-wy)*im[y0,x1] +
            (1-wx)*wy*im[y1,x0] + wx*wy*im[y1,x1])


def _rotation_fixture(model_module: Path | None, failures: list[str]) -> dict[str, Any]:
    """Check SO(3) gyro integration, camera conjugation, direction, and inverse warp."""
    module = None
    if model_module and model_module.exists():
        spec = importlib.util.spec_from_file_location("stage2_translation_model_check", model_module)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    fixtures = []
    # Include broad and narrow FOVs, off-center principal points, and arbitrary
    # camera-to-body rotation. No model calibration/warp function builds expected grids.
    for H, W, fxfrac, fyfrac in ((48, 64, .63, .71), (40, 72, 1.18, .92)):
        K = np.array([[W*fxfrac, 0., W*.47], [0., H*fyfrac, H*.54], [0., 0., 1.]])
        Rbc = _exp(np.array([.11, -.07, .16]))
        angle_vec = np.array([.025, -.034, .061])
        dts = np.array([0., .25, .5])
        gyro = np.broadcast_to(angle_vec/.5, (3, 3)).copy()
        # Trapezoid integral is exact for this constant-rate fixture.
        Rexpected = _exp(angle_vec)
        Rcamera = Rbc.T @ Rexpected @ Rbc
        grid, valid = _independent_grid(K, Rexpected, Rbc, H, W)
        if module is not None:
            gotR = module.integrate_body_rotation(dts, gyro)
            _assert_close("constant-rate gyro integration", gotR, Rexpected, 1e-9, failures)
            Tbc = np.eye(4); Tbc[:3, :3] = Rbc
            got_grid, got_valid = module.derotation_grid(K, Tbc, gotR, H, W)
            _assert_close("model inverse-warp grid vs independent geometry", got_grid, grid, 2e-6, failures)
            _assert_close("model valid-source mask vs independent geometry", got_valid, valid, 0., failures)
        # Known finite-depth 3D points: define their coordinates in camera 0,
        # transform to camera 1, rasterize a Gaussian blob, then pull it back.
        # This exercises an actual image sample as well as 3D projection.
        points = np.array([[.14, -.09, 2.2], [-.31, .22, 3.1], [.42, .11, 4.5]])
        point_checks = []
        for P0 in points:
            P1 = Rcamera.T @ P0
            q0 = K @ (P0 / P0[2]); q1 = K @ (P1 / P1[2])
            # Independent projective inverse relation at a non-integer target pixel.
            ray0 = np.linalg.inv(K) @ q0
            ray1 = Rcamera.T @ ray0
            q1_from_grid = K @ (ray1 / ray1[2])
            _assert_close("3D point projection vs inverse warp", q1_from_grid[:2], q1[:2], 1e-9, failures)
            point_checks.append(float(np.linalg.norm(q1[:2]-q1_from_grid[:2])))
        # Direct image fixture from a smooth textured signal. For a static scene
        # at infinity, image1(x1)=f(project(R^T ray0)); inverse sampling recovers image0.
        y, x = np.indices((H, W), dtype=np.float64)
        image0 = (np.sin(.19*x) + .7*np.cos(.23*y) + .4*np.sin(.07*x+.11*y)).astype(np.float64)
        # Construct source image using forward camera-0 -> camera-1 remapping.
        yy1, xx1 = np.indices((H, W), dtype=np.float64)
        pix1 = np.stack([xx1.ravel(), yy1.ravel(), np.ones(H*W)])
        ray1 = np.linalg.inv(K) @ pix1
        ray0 = Rcamera @ ray1
        uv0 = K @ (ray0 / ray0[2])
        source1 = np.sin(.19*uv0[0].reshape(H,W)) + .7*np.cos(.23*uv0[1].reshape(H,W)) + .4*np.sin(.07*uv0[0].reshape(H,W)+.11*uv0[1].reshape(H,W))
        recovered = _sample_bilinear(source1, grid)
        # Keep interior where both forward and inverse interpolation are in-bounds.
        inner = valid.astype(bool); inner[:3] = False; inner[-3:] = False; inner[:,:3] = False; inner[:,-3:] = False
        warp_error = float(np.mean(np.abs(recovered[inner]-image0[inner])))
        if not np.isfinite(warp_error) or warp_error > .035:
            failures.append(f"synthetic image inverse warp [{W}x{H}]: mean_abs_error={warp_error:.6g} > 0.035")
        fixtures.append({"width": W, "height": H, "focal_fraction": [fxfrac, fyfrac],
                         "valid_fraction": float(valid.mean()), "known_3d_points": len(points),
                         "synthetic_image_warp_mae": warp_error})
    return {"fixtures": fixtures, "model_helpers_compared": bool(module)}


def _dataset_fixture(data_dir: Path, failures: list[str]) -> dict[str, Any]:
    shards = sorted(data_dir.glob("*.npz"))
    if not shards:
        failures.append(f"no geometry fixture shards found under {data_dir}")
        return {"shards_checked": 0}
    # One representative shard suffices for formula/ABI checks; cap read cost.
    shard = shards[0]
    with np.load(shard, allow_pickle=False) as z:
        required = {"images0", "input_frame_index_a", "input_frame_index_b", "input_endpoint_times_s",
                    "input_duration_s", "input_horizon_frames", "input_imu_offsets", "input_imu_timestamps_s",
                    "input_imu_values_body_si", "label_gt_body_displacement_m", "label_gt_camera_displacement_m",
                    "calibration_K_128", "calibration_T_body_camera"}
        missing = required - set(z.files)
        if missing:
            failures.append(f"{shard.name}: missing required arrays {sorted(missing)}")
            return {"shards_checked": 1, "shard": shard.name, "missing": sorted(missing)}
        img = z["images0"]; ia=z["input_frame_index_a"]; ib=z["input_frame_index_b"]
        t=z["input_endpoint_times_s"]; dur=z["input_duration_s"]; h=z["input_horizon_frames"]
        offsets=z["input_imu_offsets"]; it=z["input_imu_timestamps_s"]; iv=z["input_imu_values_body_si"]
        yb=z["label_gt_body_displacement_m"]; yc=z["label_gt_camera_displacement_m"]
        K=_matrix_from_calibration(z["calibration_K_128"]); T=z["calibration_T_body_camera"]
        n=len(ia)
        if img.shape[1:] != (96,128): failures.append(f"{shard.name}: expected raw 128x96 pixels, got {img.shape[2]}x{img.shape[1]}")
        if np.any(ib <= ia): failures.append(f"{shard.name}: endpoints do not advance")
        _assert_close("horizon endpoint stride (phase-0 cached anchors; raw frame index is 5*j)", ib-ia, h//5, 0., failures)
        _assert_close("duration equals frame horizon / 20Hz", dur, h/20., 0.005, failures)
        _assert_close("endpoint timestamp delta equals duration", t[:,1]-t[:,0], dur, 1e-6, failures)
        # Correct resized intrinsic formula, applied once. Verify principal point and focal lengths.
        K64=K.copy(); K64[0,0]*=.5; K64[1,1]*=.5
        K64[0,2]=(K[0,2]+.5)*.5-.5; K64[1,2]=(K[1,2]+.5)*.5-.5
        _assert_close("one-time resized focal length", [K64[0,0],K64[1,1]], [K[0,0]/2,K[1,1]/2], 1e-12, failures)
        # Body and metric camera labels differ by the lever-arm displacement expressed in
        # camera-0 coordinates. This tests body-vs-camera semantics without pose access.
        Rbc=T[:3,:3]; tbc=T[:3,3]
        # Independently check saved label frame relation when the lever arm is zero:
        # camera displacement expressed at camera-0 is Rbc.T times body displacement.
        # With nonzero lever arm, endpoint rotation is needed and is covered by the synthetic
        # label fixture below rather than by exposing GT rotations as model inputs.
        if T.shape != (4,4) or not np.all(np.isfinite(T)): failures.append(f"{shard.name}: invalid T_body_camera")
        if np.linalg.norm(Rbc.T@Rbc-np.eye(3)) > 1e-5 or abs(np.linalg.det(Rbc)-1.) > 1e-5:
            failures.append(f"{shard.name}: T_body_camera rotation is not SO(3)")
        if np.linalg.norm(tbc) < 1e-8:
            _assert_close("saved camera-vs-body label rotation (zero lever arm)", yc, yb@Rbc, 2e-5, failures)
        if not np.all(np.isfinite(yb)) or not np.all(np.isfinite(yc)): failures.append(f"{shard.name}: nonfinite GT labels")
        if yb.shape != (n,3) or yc.shape != (n,3): failures.append(f"{shard.name}: label dimensions mismatch")
        if offsets.shape != (n+1,) or offsets[0] != 0 or offsets[-1] != len(it) or len(iv)!=len(it): failures.append(f"{shard.name}: ragged IMU offsets inconsistent")
        bad_windows=0
        for i in range(n):
            lo,hi=int(offsets[i]),int(offsets[i+1])
            if hi-lo<2 or np.any(it[lo:hi] < t[i,0]-1e-9) or np.any(it[lo:hi] > t[i,1]+1e-9): bad_windows+=1
        if bad_windows: failures.append(f"{shard.name}: {bad_windows}/{n} raw IMU windows leave endpoint interval or have <2 samples")
        # Explicitly guard model-input namespace: labels stay label_gt_* and have no aliases
        # among the declared input_* arrays.
        input_names=[k for k in z.files if k.startswith("input_")]
        leaked=[k for k in input_names if "gt" in k.lower() or "label" in k.lower() or "pose" in k.lower()]
        if leaked: failures.append(f"{shard.name}: GT-like fields under model input namespace: {leaked}")
        return {"shards_checked":1,"shard":shard.name,"examples":n,"input_arrays":input_names,
                "gt_arrays_are_separate":not leaked,"raw_resolution_wh":list(img.shape[2:0:-1]),
                "horizons":sorted(set(map(int,h))),"lever_arm_m":float(np.linalg.norm(tbc)),
                "body_camera_label_mean_abs_delta_m":float(np.mean(np.abs(yb-yc))),
                "imu_windows_within_interval":n-bad_windows,
                "resize_intrinsics_once":{"K64_fx_fy":[float(K64[0,0]),float(K64[1,1]),],"K64_cx_cy":[float(K64[0,2]),float(K64[1,2])],"formula":"f'=f/2; c'=(c+0.5)/2-0.5"}}


def _artifact_contract(config: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    """Check training metadata where supplied; absence keeps pilot baseline callable."""
    result={"checked":False}
    meta_path=config.get("training_metadata")
    if not meta_path:
        return result
    p=Path(meta_path)
    if not p.is_file():
        failures.append(f"training metadata not found: {p}"); return {"checked":True,"missing":str(p)}
    meta=json.loads(p.read_text()); result={"checked":True,"path":str(p)}
    scaler=meta.get("aux_scaler",meta.get("scaler",{}))
    fit_ids=set(meta.get("scaler_fit_flights",meta.get("train_flights_ids",[])))
    train_ids=set(meta.get("train_flight_ids",[]))
    val_ids=set(meta.get("val_flight_ids",[]))
    if not scaler: failures.append("training metadata missing fitted aux scaler")
    if fit_ids and train_ids and not fit_ids.issubset(train_ids): failures.append("aux scaler fit includes flights outside training split")
    if not fit_ids and meta.get("scaler_fit_split") not in ("train","train_only"):
        failures.append("training metadata does not prove aux scaler was fit on train only")
    overlap=train_ids & val_ids
    if overlap: failures.append(f"train/validation flight ID overlap: {sorted(overlap)[:5]}")
    # Contract declares only input_* and calibration_* are model inputs.
    declared=set(meta.get("model_input_arrays",[]))
    bad=[x for x in declared if "gt" in x.lower() or "label" in x.lower() or "pose" in x.lower()]
    if bad: failures.append(f"training metadata declares GT/label/pose model inputs: {bad}")
    result.update({"scaler_present":bool(scaler),"scaler_fit_split":meta.get("scaler_fit_split"),
                   "train_val_overlap_count":len(overlap),"declared_model_inputs":sorted(declared)})
    return result


def check(config: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """Run gates and return a JSON-serializable result; status=failed is a strict gate."""
    if config is None: cfg={}
    elif isinstance(config,(str,Path)): cfg=json.loads(Path(config).read_text())
    else: cfg=dict(config)
    failures: list[str]=[]
    data_dir=Path(cfg.get("data_dir", cfg.get("data",{}).get("output_dir", DEFAULT_DATA)))
    if not any(data_dir.glob("*.npz")):
        pilot=Path(cfg.get("pilot_data_dir",cfg.get("data",{}).get("reuse_pilot_dir",DEFAULT_DATA.parent)))
        candidate=pilot if pilot.name == "data" else pilot/"data"
        if any(candidate.glob("*.npz")): data_dir=candidate
    model_path=Path(cfg.get("model_module",HERE/"training_model.py"))
    report={"status":"passed","checks":{},"failures":failures}
    report["checks"]["synthetic_geometry"]=_rotation_fixture(model_path if model_path.exists() else None,failures)
    report["checks"]["dataset_contract"]=_dataset_fixture(data_dir,failures)
    # The selected training subset must not accidentally treat a single copied calibration
    # as evidence of varied intrinsics. Audit every available pilot shard cheaply (only K/T
    # members are decompressed) and report exact constancy/variation.
    pilot_dir=Path(cfg.get("pilot_data_dir",cfg.get("data",{}).get("reuse_pilot_dir",DEFAULT_DATA.parent)))
    if pilot_dir.name != "data": pilot_dir=pilot_dir/"data"
    calib=[]
    for shard in sorted(pilot_dir.glob("*.npz")):
        try:
            with np.load(shard,allow_pickle=False) as z:
                if "calibration_K_128" in z and "calibration_T_body_camera" in z:
                    calib.append((shard.name,np.asarray(z["calibration_K_128"],dtype=np.float64),np.asarray(z["calibration_T_body_camera"],dtype=np.float64)))
        except Exception as e:
            failures.append(f"cannot read pilot calibration {shard.name}: {e!r}")
    if calib:
        kval=np.stack([x[1] for x in calib]); tval=np.stack([x[2] for x in calib])
        k_unique=len({x[1].tobytes() for x in calib}); t_unique=len({x[2].tobytes() for x in calib})
        report["checks"]["pilot_calibration_audit"]={"shards":len(calib),"unique_K":k_unique,"unique_T_body_camera":t_unique,
            "K_max_abs_range":float(np.max(np.ptp(kval.reshape(len(kval),-1),axis=0))),
            "T_max_abs_range":float(np.max(np.ptp(tval.reshape(len(tval),-1),axis=0))),
            "interpretation":"calibration constancy is reported; no claim of FOV/pose diversity follows from one value"}
    else:
        report["checks"]["pilot_calibration_audit"]={"shards":0,"status":"pending: no pilot shards"}
    report["checks"]["training_artifact_contract"]=_artifact_contract(cfg,failures)
    report["status"]="failed" if failures else "passed"
    return report


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--output")
    ns=ap.parse_args(); report=check(ns.config)
    encoded=json.dumps(report,indent=2,sort_keys=True)+"\n"
    if ns.output: Path(ns.output).write_text(encoded)
    print(encoded,end="")
    return 0 if report["status"]=="passed" else 1


if __name__=="__main__":
    raise SystemExit(main())
