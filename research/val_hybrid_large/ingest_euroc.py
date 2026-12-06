"""Ingest EuRoC MAV (all 11 flights, cam0+cam1, clean + real-degraded) into hybrid_large."""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from huggingface_hub import get_token, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

SEB_ROOT = common.SEB_ROOT
OUT_ROOT = SEB_ROOT / "hybrid_large"
META_DIR = SEB_ROOT / "hybrid_large_meta"
HF_CACHE = common.SEB_TMP / "hf"

EUROC_ZIPS = ["vicon_room1.zip", "vicon_room2.zip", "machine_hall.zip"]
VAL_FLIGHTS = {"MH_05_difficult", "V1_03_difficult", "V2_03_difficult"}


def _unlink_hf_blob(dl_path: str) -> None:
    p = Path(dl_path)
    try:
        real = p.resolve()
        if p.is_symlink():
            p.unlink(missing_ok=True)
        if real.exists():
            real.unlink(missing_ok=True)
    except Exception as e:
        print(f"Warn unlink {dl_path}: {e}")


def _parse_csv_rows(raw: bytes) -> list[list[str]]:
    out = []
    for ln in raw.decode("utf-8", "ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        out.append([c.strip() for c in ln.split(",")])
    return out


def process_nested_euroc(
    seq_name: str,
    raw_zip_bytes: bytes,
    split: str,
    writer: common.ShardWriter,
) -> None:
    scene_id = f"euroc_{seq_name}"
    with zipfile.ZipFile(io.BytesIO(raw_zip_bytes)) as zf:
        # Parse IMU
        imu_rows = _parse_csv_rows(zf.read("mav0/imu0/data.csv"))
        imu_t = np.array([int(r[0]) * 1e-9 for r in imu_rows], dtype=np.float64)
        imu_w = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in imu_rows], dtype=np.float64)
        imu_a = np.array([[float(r[4]), float(r[5]), float(r[6])] for r in imu_rows], dtype=np.float64)

        # Parse state_groundtruth_estimate0 (p_x..z, q_w, q_x, q_y, q_z) -> xyzw
        gt_rows = _parse_csv_rows(zf.read("mav0/state_groundtruth_estimate0/data.csv"))
        gt_t = np.array([int(r[0]) * 1e-9 for r in gt_rows], dtype=np.float64)
        gt_p = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in gt_rows], dtype=np.float64)
        gt_q = np.array([[float(r[5]), float(r[6]), float(r[7]), float(r[4])] for r in gt_rows], dtype=np.float64)

        t_min = max(float(imu_t[0]), float(gt_t[0]))
        t_max = min(float(imu_t[-1]), float(gt_t[-1]))
        spans = common.find_continuous_segments(gt_t, t_min, t_max, max_gap_s=0.25, min_dur_s=40.0)
        clips: list[tuple[float, float]] = []
        for a, b in spans:
            clips.extend(common.slice_non_overlapping_clips(a, b, target_clip_s=75.0, min_clip_s=45.0, max_clip_s=115.0))

        for cam_name in ("cam0", "cam1"):
            cam_cfg = yaml.safe_load(zf.read(f"mav0/{cam_name}/sensor.yaml"))
            T_BS = np.array(cam_cfg["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
            T_cam_imu_src = np.linalg.inv(T_BS)
            mx, my, valid_frac = common.build_remap(
                intr=cam_cfg["intrinsics"],
                dist_coeffs=cam_cfg["distortion_coefficients"],
                dist_model=cam_cfg["distortion_model"],
                src_wh=tuple(cam_cfg["resolution"]),
            )
            assert valid_frac > 0.90, f"{seq_name}/{cam_name} valid_frac={valid_frac}"

            cam_rows = _parse_csv_rows(zf.read(f"mav0/{cam_name}/data.csv"))
            cam_t = np.array([int(r[0]) * 1e-9 for r in cam_rows], dtype=np.float64)
            cam_fns = [f"mav0/{cam_name}/data/{r[1]}" for r in cam_rows]

            for c_idx, (t0, t1) in enumerate(clips):
                seed_base = abs(hash(f"{seq_name}_{cam_name}_{c_idx}")) % (2**31)
                rng_c = np.random.default_rng(seed_base)
                sel_idx, frame_times = common.resample_20hz_indices(cam_t, t0, t1, rng_c)
                if len(sel_idx) < 400:
                    continue

                # Decode & remap selected frames once
                frames_cln = np.empty((len(sel_idx), 240, 320), dtype=np.uint8)
                for k, si in enumerate(sel_idx):
                    buf = np.frombuffer(zf.read(cam_fns[si]), dtype=np.uint8)
                    im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                    frames_cln[k] = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                imu_out, gt_out = common.transform_imu_and_gt(
                    imu_t=imu_t, imu_a=imu_a, imu_w=imu_w, src_imu_hz=200.0,
                    gt_t=gt_t, gt_p_W_imusrc=gt_p, gt_q_W_imusrc_xyzw=gt_q,
                    T_cam_imu_src=T_cam_imu_src, t0=t0, t1=t1,
                )

                # Sanity check gravity alignment on first 200 samples
                idx_g = np.clip(np.searchsorted(gt_out[:, 0], imu_out[:200, 0]) - 1, 0, len(gt_out) - 1)
                g_mean = (common.q_xyzw_to_R(gt_out[idx_g, 4:8]) @ imu_out[:200, 1:4, None])[..., 0].mean(0)
                assert g_mean[2] > 7.0 and abs(g_mean[0]) < 3.0 and abs(g_mean[1]) < 3.0, (
                    f"{seq_name}/{cam_name} gravity check failed: {g_mean}"
                )

                # Write clean episode
                ep_cln = f"eu_{seq_name}_{cam_name}_c{c_idx}_cln"
                cfg = common.make_real_config(ep_cln, len(frame_times))
                writer.add_episode(
                    ep_id=ep_cln, split=split, domain="real", source="euroc", scene_id=scene_id,
                    frames=frames_cln, frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
                    T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
                    intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
                    dup_indices=np.array([], dtype=np.int32), config_dict=cfg,
                    is_degraded=False, fov_deg=common.REAL_FOV_DEG,
                )

                # Write degraded variants (4 for train, 2 for val)
                n_deg = 2 if split == "val" else 4
                for d_idx in range(n_deg):
                    rng_d = np.random.default_rng(seed_base + 1000 + d_idx)
                    f_deg, dups = common.degrade_clip(frames_cln, rng_d)
                    ep_deg = f"eu_{seq_name}_{cam_name}_c{c_idx}_d{d_idx}"
                    cfg_d = common.make_real_config(ep_deg, len(frame_times))
                    writer.add_episode(
                        ep_id=ep_deg, split=split, domain="real", source="euroc", scene_id=scene_id,
                        frames=f_deg, frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
                        T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
                        intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
                        dup_indices=dups, config_dict=cfg_d,
                        is_degraded=True, fov_deg=common.REAL_FOV_DEG,
                    )
        print(f"Finished {seq_name} ({split}): clips={len(clips)}, train={len(writer_tr.metas) if split=='train' else '-'}, val={len(writer_va.metas) if split=='val' else '-'}")


if __name__ == "__main__":
    tok = get_token()
    os.environ["HF_HOME"] = str(HF_CACHE)
    META_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = META_DIR / "euroc.jsonl"

    writer_tr = common.ShardWriter(OUT_ROOT, "train/real-eu", max_episodes=55)
    writer_va = common.ShardWriter(OUT_ROOT, "val/real-eu", max_episodes=55)

    for zname in EUROC_ZIPS:
        print(f"Downloading {zname}...")
        dl = hf_hub_download("GlowBond/EuRoC_MAV_Dataset", zname, repo_type="dataset", token=tok)
        with zipfile.ZipFile(dl) as outer:
            nested = sorted(n for n in outer.namelist() if n.endswith(".zip") and "/._" not in n)
            for nz in nested:
                seq_name = Path(nz).stem
                split = "val" if seq_name in VAL_FLIGHTS else "train"
                w = writer_va if split == "val" else writer_tr
                print(f"  Processing {seq_name} ({split})...")
                raw_b = outer.read(nz)
                process_nested_euroc(seq_name, raw_b, split, w)
        _unlink_hf_blob(dl)
        print(f"Cleaned cached {zname}")

    all_rows = writer_tr.close() + writer_va.close()
    with open(meta_out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DONE EuRoC: total={len(all_rows)} episodes -> {meta_out}")
