"""Ingest TUM-VI room1..6 (cam0 + cam1, clean + real-degraded) into hybrid_large."""
from __future__ import annotations

import json
import sys
import tarfile
import urllib.request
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

ROOMS = [
    ("room4", "val"),
    ("room5", "val"),
    ("room6", "val"),
    ("room1", "train"),
    ("room2", "train"),
    ("room3", "train"),
]


def _parse_csv(raw: bytes) -> list[list[str]]:
    out = []
    for ln in raw.decode("utf-8", "ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        out.append([c.strip() for c in ln.split(",")])
    return out


def process_tumvi_room(room: str, split: str, tar_path: Path, writer: common.ShardWriter) -> int:
    prefix = f"dataset-{room}_512_16"
    scene_id = f"tumvi_{room}"
    added = 0
    with tarfile.open(tar_path, "r") as tf:
        camchain = yaml.safe_load(tf.extractfile(f"{prefix}/dso/camchain.yaml").read())
        imu_rows = _parse_csv(tf.extractfile(f"{prefix}/mav0/imu0/data.csv").read())
        imu_t = np.array([int(r[0]) * 1e-9 for r in imu_rows], dtype=np.float64)
        imu_w = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in imu_rows], dtype=np.float64)
        imu_a = np.array([[float(r[4]), float(r[5]), float(r[6])] for r in imu_rows], dtype=np.float64)
        src_imu_hz = float(1.0 / np.median(np.diff(imu_t)))

        gt_rows = _parse_csv(tf.extractfile(f"{prefix}/dso/gt_imu.csv").read())
        gt_t = np.array([int(r[0]) * 1e-9 for r in gt_rows], dtype=np.float64)
        gt_p = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in gt_rows], dtype=np.float64)
        gt_q = np.array([[float(r[5]), float(r[6]), float(r[7]), float(r[4])] for r in gt_rows], dtype=np.float64)

        t_min = max(float(imu_t[0]), float(gt_t[0]))
        t_max = min(float(imu_t[-1]), float(gt_t[-1]))
        spans = common.find_continuous_segments(gt_t, t_min, t_max, max_gap_s=0.25, min_dur_s=28.0)
        clips: list[tuple[float, float]] = []
        for a, b in spans:
            clips.extend(common.slice_non_overlapping_clips(a, b, target_clip_s=70.0, min_clip_s=28.0, max_clip_s=120.0))

        for cam_name in ("cam0", "cam1"):
            ccfg = camchain[cam_name]
            T_cam_imu_src = np.array(ccfg["T_cam_imu"], dtype=np.float64).reshape(4, 4)
            mx, my, valid_frac = common.build_remap(
                intr=ccfg["intrinsics"],
                dist_coeffs=ccfg["distortion_coeffs"],
                dist_model=ccfg["distortion_model"],
                src_wh=tuple(ccfg["resolution"]),
            )
            assert valid_frac > 0.95, f"{room}/{cam_name} valid_frac={valid_frac}"

            cam_rows = _parse_csv(tf.extractfile(f"{prefix}/mav0/{cam_name}/data.csv").read())
            cam_t = np.array([int(r[0]) * 1e-9 for r in cam_rows], dtype=np.float64)
            cam_fns = [f"{prefix}/mav0/{cam_name}/data/{r[1]}" for r in cam_rows]
            # Build fast tar member lookup
            members = {m.name: m for m in tf.getmembers() if m.name.startswith(f"{prefix}/mav0/{cam_name}/data/")}

            for c_idx, (t0, t1) in enumerate(clips):
                seed_base = abs(hash(f"tum_{room}_{cam_name}_{c_idx}")) % (2**31)
                rng_c = np.random.default_rng(seed_base)
                sel_idx, frame_times = common.resample_20hz_indices(cam_t, t0, t1, rng_c)
                if len(sel_idx) < 500:
                    continue

                frames_cln = np.empty((len(sel_idx), 240, 320), dtype=np.uint8)
                for k, si in enumerate(sel_idx):
                    buf = np.frombuffer(tf.extractfile(members[cam_fns[si]]).read(), dtype=np.uint8)
                    im16 = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                    im8 = (im16 >> 8).astype(np.uint8) if im16.dtype == np.uint16 else im16
                    frames_cln[k] = cv2.remap(im8, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                imu_out, gt_out = common.transform_imu_and_gt(
                    imu_t=imu_t, imu_a=imu_a, imu_w=imu_w, src_imu_hz=src_imu_hz,
                    gt_t=gt_t, gt_p_W_imusrc=gt_p, gt_q_W_imusrc_xyzw=gt_q,
                    T_cam_imu_src=T_cam_imu_src, t0=t0, t1=t1,
                )

                idx_g = np.clip(np.searchsorted(gt_out[:, 0], imu_out[:200, 0]) - 1, 0, len(gt_out) - 1)
                g_mean = (common.q_xyzw_to_R(gt_out[idx_g, 4:8]) @ imu_out[:200, 1:4, None])[..., 0].mean(0)
                assert g_mean[2] > 7.0 and abs(g_mean[0]) < 3.0 and abs(g_mean[1]) < 3.0, (
                    f"{room}/{cam_name} gravity check failed: {g_mean}"
                )

                ep_cln = f"tum_{room}_{cam_name}_c{c_idx}_cln"
                cfg = common.make_real_config(ep_cln, len(frame_times))
                writer.add_episode(
                    ep_id=ep_cln, split=split, domain="real", source="tumvi", scene_id=scene_id,
                    frames=frames_cln, frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
                    T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
                    intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
                    dup_indices=np.array([], dtype=np.int32), config_dict=cfg,
                    is_degraded=False, fov_deg=common.REAL_FOV_DEG,
                )
                added += 1

                n_deg = 2 if split == "val" else 5
                for d_idx in range(n_deg):
                    rng_d = np.random.default_rng(seed_base + 1000 + d_idx)
                    f_deg, dups = common.degrade_clip(frames_cln, rng_d)
                    ep_deg = f"tum_{room}_{cam_name}_c{c_idx}_d{d_idx}"
                    cfg_d = common.make_real_config(ep_deg, len(frame_times))
                    writer.add_episode(
                        ep_id=ep_deg, split=split, domain="real", source="tumvi", scene_id=scene_id,
                        frames=f_deg, frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
                        T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
                        intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
                        dup_indices=dups, config_dict=cfg_d,
                        is_degraded=True, fov_deg=common.REAL_FOV_DEG,
                    )
                    added += 1
    return added


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = META_DIR / "tumvi.jsonl"

    writer_tr = common.ShardWriter(OUT_ROOT, "train/real-tum", max_episodes=55)
    writer_va = common.ShardWriter(OUT_ROOT, "val/real-tum", max_episodes=55)

    rooms_run = [(r, s) for (r, s) in ROOMS if not (args.train_only and s == "val")]
    for room, split in rooms_run:
        fname = f"dataset-{room}_512_16.tar"
        tpath = STAGE_DIR / fname
        url = f"https://cdn3.vision.in.tum.de/tumvi/exported/euroc/512_16/{fname}"
        if not tpath.exists():
            print(f"Downloading {fname} ({split})...")
            urllib.request.urlretrieve(url, tpath)
        w = writer_va if split == "val" else writer_tr
        try:
            n_add = process_tumvi_room(room, split, tpath, w)
            print(f"  {room} ({split}): added {n_add} episodes")
        finally:
            tpath.unlink(missing_ok=True)

    new_rows = writer_tr.close() + writer_va.close()
    prev_rows = []
    if args.train_only and meta_out.exists():
        prev_rows = [json.loads(ln) for ln in meta_out.read_text().splitlines() if ln.strip() and json.loads(ln)["split"] == "val"]
    all_rows = prev_rows + new_rows
    with open(meta_out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DONE TUM-VI: new={len(new_rows)}, total={len(all_rows)} episodes -> {meta_out}")
