"""Ingest UZH-FPV (all 16 physical flights across davis + snapdragon cam0/cam1) into hybrid_large."""
from __future__ import annotations

import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

SEB_ROOT = common.SEB_ROOT
OUT_ROOT = SEB_ROOT / "hybrid_large"
META_DIR = SEB_ROOT / "hybrid_large_meta"
STAGE_DIR = common.SEB_TMP / "hl_stage"
CALIB_DIR = common.SEB_TMP / "uzh_calib"

BASE_URL = "http://rpg.ifi.uzh.ch/datasets/uzh-fpv-newer-versions/v3"

FLIGHTS = [
    ("indoor_45_2", "indoor_45"),
    ("indoor_45_4", "indoor_45"),
    ("indoor_45_9", "indoor_45"),
    ("indoor_45_12", "indoor_45"),
    ("indoor_45_13", "indoor_45"),
    ("indoor_45_14", "indoor_45"),
    ("indoor_forward_3", "indoor_forward"),
    ("indoor_forward_5", "indoor_forward"),
    ("indoor_forward_6", "indoor_forward"),
    ("indoor_forward_7", "indoor_forward"),
    ("indoor_forward_9", "indoor_forward"),
    ("indoor_forward_10", "indoor_forward"),
    ("outdoor_45_1", "outdoor_45"),
    ("outdoor_forward_1", "outdoor_forward"),
    ("outdoor_forward_3", "outdoor_forward"),
    ("outdoor_forward_5", "outdoor_forward"),
]

VAL_FLIGHTS = {"indoor_45_9", "indoor_forward_7", "outdoor_45_1", "outdoor_forward_3"}


def load_uzh_calib(env_prefix: str, sensor: str) -> dict:
    cal_zip = CALIB_DIR / f"{env_prefix}_calib_{sensor}.zip"
    if not cal_zip.exists():
        url = f"http://rpg.ifi.uzh.ch/datasets/uzh-fpv/calib/{cal_zip.name}"
        urllib.request.urlretrieve(url, cal_zip)
    with zipfile.ZipFile(cal_zip) as zf:
        imucam = next(n for n in zf.namelist() if "camchain-imucam" in n and n.endswith(".yaml"))
        return yaml.safe_load(zf.read(imucam))


def _parse_space_rows(raw: bytes) -> list[list[str]]:
    out = []
    for ln in raw.decode("utf-8", "ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        out.append(ln.split())
    return out


def process_uzh_stream(
    zf: zipfile.ZipFile,
    flight: str,
    sensor: str,
    cam_tag: str,
    cam_cfg: dict,
    img_txt_name: str,
    imu_t: np.ndarray,
    imu_w: np.ndarray,
    imu_a: np.ndarray,
    src_imu_hz: float,
    gt_t: np.ndarray,
    gt_p: np.ndarray,
    gt_q: np.ndarray,
    split: str,
    writer: common.ShardWriter,
) -> int:
    scene_id = f"uzh_{flight}"
    T_cam_imu_src = np.array(cam_cfg["T_cam_imu"], dtype=np.float64).reshape(4, 4)
    mx, my, valid_frac = common.build_remap(
        intr=cam_cfg["intrinsics"],
        dist_coeffs=cam_cfg["distortion_coeffs"],
        dist_model=cam_cfg["distortion_model"],
        src_wh=tuple(cam_cfg["resolution"]),
    )
    assert valid_frac > 0.90, f"{flight}/{sensor}/{cam_tag} valid_frac={valid_frac}"

    tshift = float(cam_cfg.get("timeshift_cam_imu", 0.0))
    im_rows = _parse_space_rows(zf.read(img_txt_name))
    cam_t = np.array([float(r[1]) + tshift for r in im_rows], dtype=np.float64)
    cam_fns = [r[2] for r in im_rows]

    t_min = max(float(imu_t[0]), float(gt_t[0]), float(cam_t[0]))
    t_max = min(float(imu_t[-1]), float(gt_t[-1]), float(cam_t[-1]))
    spans = common.find_continuous_segments(gt_t, t_min, t_max, max_gap_s=0.25, min_dur_s=20.0)
    clips: list[tuple[float, float]] = []
    for a, b in spans:
        clips.extend(common.slice_non_overlapping_clips(a, b, target_clip_s=75.0, min_clip_s=20.0, max_clip_s=115.0))

    added = 0
    for c_idx, (t0, t1) in enumerate(clips):
        seed_base = abs(hash(f"uzh_{flight}_{sensor}_{cam_tag}_{c_idx}")) % (2**31)
        rng_c = np.random.default_rng(seed_base)
        sel_idx, frame_times = common.resample_20hz_indices(cam_t, t0, t1, rng_c)
        if len(sel_idx) < 300:
            continue

        frames_cln = np.empty((len(sel_idx), 240, 320), dtype=np.uint8)
        for k, si in enumerate(sel_idx):
            buf = np.frombuffer(zf.read(cam_fns[si]), dtype=np.uint8)
            im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            frames_cln[k] = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        imu_out, gt_out = common.transform_imu_and_gt(
            imu_t=imu_t, imu_a=imu_a, imu_w=imu_w, src_imu_hz=src_imu_hz,
            gt_t=gt_t, gt_p_W_imusrc=gt_p, gt_q_W_imusrc_xyzw=gt_q,
            T_cam_imu_src=T_cam_imu_src, t0=t0, t1=t1,
        )

        # Gravity check (world +z up)
        idx_g = np.clip(np.searchsorted(gt_out[:, 0], imu_out[:200, 0]) - 1, 0, len(gt_out) - 1)
        g_mean = (common.q_xyzw_to_R(gt_out[idx_g, 4:8]) @ imu_out[:200, 1:4, None])[..., 0].mean(0)
        assert g_mean[2] > 5.0 and abs(g_mean[0]) < 4.5 and abs(g_mean[1]) < 4.5, (
            f"{flight}/{sensor}/{cam_tag} gravity check failed: {g_mean}"
        )

        ep_cln = f"uzh_{flight}_{sensor}_{cam_tag}_c{c_idx}_cln"
        cfg = common.make_real_config(ep_cln, len(frame_times))
        writer.add_episode(
            ep_id=ep_cln, split=split, domain="real", source="uzh_fpv", scene_id=scene_id,
            frames=frames_cln, frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
            T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
            intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
            dup_indices=np.array([], dtype=np.int32), config_dict=cfg,
            is_degraded=False, fov_deg=common.REAL_FOV_DEG,
        )
        added += 1

        n_deg = 1 if split == "val" else 4
        for d_idx in range(n_deg):
            rng_d = np.random.default_rng(seed_base + 1000 + d_idx)
            f_deg, dups = common.degrade_clip(frames_cln, rng_d)
            ep_deg = f"uzh_{flight}_{sensor}_{cam_tag}_c{c_idx}_d{d_idx}"
            cfg_d = common.make_real_config(ep_deg, len(frame_times))
            writer.add_episode(
                ep_id=ep_deg, split=split, domain="real", source="uzh_fpv", scene_id=scene_id,
                frames=f_deg, frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
                T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
                intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
                dup_indices=dups, config_dict=cfg_d,
                is_degraded=True, fov_deg=common.REAL_FOV_DEG,
            )
            added += 1
    return added


if __name__ == "__main__":
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = META_DIR / "uzh_fpv.jsonl"

    writer_tr = common.ShardWriter(OUT_ROOT, "train/real-uzh", max_episodes=55)
    writer_va = common.ShardWriter(OUT_ROOT, "val/real-uzh", max_episodes=55)

    for flight, env_prefix in FLIGHTS:
        split = "val" if flight in VAL_FLIGHTS else "train"
        w = writer_va if split == "val" else writer_tr
        for sensor in ("davis", "snapdragon"):
            zname = f"{flight}_{sensor}_with_gt.zip"
            zpath = STAGE_DIR / zname
            url = f"{BASE_URL}/{zname}"
            print(f"Downloading {zname} ({split})...")
            try:
                urllib.request.urlretrieve(url, zpath)
                calib = load_uzh_calib(env_prefix, sensor)
                with zipfile.ZipFile(zpath) as zf:
                    imu_rows = _parse_space_rows(zf.read("imu.txt"))
                    imu_t = np.array([float(r[1]) for r in imu_rows], dtype=np.float64)
                    imu_w = np.array([[float(r[2]), float(r[3]), float(r[4])] for r in imu_rows], dtype=np.float64)
                    imu_a = np.array([[float(r[5]), float(r[6]), float(r[7])] for r in imu_rows], dtype=np.float64)
                    src_imu_hz = float(1.0 / np.median(np.diff(imu_t)))

                    gt_rows = _parse_space_rows(zf.read("groundtruth.txt"))
                    gt_t = np.array([float(r[0]) for r in gt_rows], dtype=np.float64)
                    gt_p = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in gt_rows], dtype=np.float64)
                    gt_q = np.array([[float(r[4]), float(r[5]), float(r[6]), float(r[7])] for r in gt_rows], dtype=np.float64)

                    if sensor == "davis":
                        n_add = process_uzh_stream(
                            zf, flight, "dav", "cam0", calib["cam0"], "images.txt",
                            imu_t, imu_w, imu_a, src_imu_hz, gt_t, gt_p, gt_q, split, w,
                        )
                    else:
                        n_add = 0
                        for ck, itxt in [("cam0", "left_images.txt"), ("cam1", "right_images.txt")]:
                            if itxt in zf.namelist():
                                n_add += process_uzh_stream(
                                    zf, flight, "snap", ck, calib[ck], itxt,
                                    imu_t, imu_w, imu_a, src_imu_hz, gt_t, gt_p, gt_q, split, w,
                                )
                print(f"  {zname}: added {n_add} episodes (gt_dur={gt_t[-1]-gt_t[0]:.1f}s)")
            finally:
                zpath.unlink(missing_ok=True)

    all_rows = writer_tr.close() + writer_va.close()
    with open(meta_out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DONE UZH-FPV: total={len(all_rows)} episodes -> {meta_out}")
