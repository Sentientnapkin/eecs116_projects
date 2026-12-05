"""Ingest Hilti SLAM Challenge 2021 (UZH_Tracking_Area_Run_2 val + LAB_Survey_2 train, cam0..cam4)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from huggingface_hub import get_token, hf_hub_download
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

SEB_ROOT = common.SEB_ROOT
OUT_ROOT = SEB_ROOT / "hybrid_large"
META_DIR = SEB_ROOT / "hybrid_large_meta"
HF_CACHE = common.SEB_TMP / "hf"

RUNS = [
    ("UZH_Tracking_Area_Run_2", "val", "hilti_uzh_tracking2"),
    ("LAB_Survey_2", "train", "hilti_lab_survey2"),
]
CAMS = ["cam0", "cam1", "cam2", "cam3", "cam4"]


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


def encode_mp4_fps(frames: np.ndarray, fps: float) -> bytes:
    """Encode (N, 240, 320) grayscale frames at given fps via ffmpeg."""
    import subprocess
    import tempfile

    n, h, w = frames.shape
    assert (w, h) == (320, 240)
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(common.SEB_TMP), delete=True) as tf:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "10", "-pix_fmt", "yuv444p",
            "-movflags", "+faststart", tf.name,
        ]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        _, err = p.communicate(np.ascontiguousarray(frames, dtype=np.uint8).tobytes())
        if p.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({p.returncode}): {err.decode('utf-8', 'ignore')}")
        return Path(tf.name).read_bytes()


def process_hilti_run(
    run_name: str,
    split: str,
    scene_id: str,
    bag_path: str,
    gt_path: str,
    calib: dict,
    writer: common.ShardWriter,
) -> int:
    # Load & sort/dedup GT (LAB_Survey_2_imu.txt has duplicated unsorted rows)
    gt_rows = [
        [float(x) for x in ln.split()]
        for ln in Path(gt_path).read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    gt_arr = np.array(gt_rows, dtype=np.float64)
    _, uniq_idx = np.unique(gt_arr[:, 0], return_index=True)
    gt_arr = gt_arr[uniq_idx]
    gt_t = gt_arr[:, 0]
    gt_p = gt_arr[:, 1:4]
    gt_q = gt_arr[:, 4:8]  # xyzw

    # Prebuild remaps & extrinsics per camera
    remaps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    topic_to_cam: dict[str, str] = {}
    for ck in CAMS:
        sc = calib["sensors"][ck]
        T_imu_cam = np.eye(4, dtype=np.float64)
        T_imu_cam[:3, :3] = common.q_xyzw_to_R(np.array(sc["extrinsics"]["quaternion"], dtype=np.float64))
        T_imu_cam[:3, 3] = np.array(sc["extrinsics"]["translation"], dtype=np.float64)
        T_cam_imu_src = np.linalg.inv(T_imu_cam)

        pr = sc["intrinsics"]["parameters"]
        mx, my, vfrac = common.build_remap(
            intr=(pr["fx"], pr["fy"], pr["cx"], pr["cy"]),
            dist_coeffs=[pr["k1"], pr["k2"], pr["k3"], pr["k4"]],
            dist_model="KannalaBrandt",
            src_wh=tuple(pr["image_size"]),
        )
        assert vfrac > 0.99, f"{run_name}/{ck} vfrac={vfrac}"
        remaps[ck] = (mx, my, T_cam_imu_src)
        topic_to_cam[f"/alphasense/{ck}/image_raw"] = ck

    # Single sequential pass over bag reading /alphasense/imu + cam0..cam4, remapping immediately to 320x240
    ts = get_typestore(Stores.ROS1_NOETIC)
    imu_t_list, imu_a_list, imu_w_list = [], [], []
    cam_t_dict: dict[str, list[float]] = {ck: [] for ck in CAMS}
    cam_f_dict: dict[str, list[np.ndarray]] = {ck: [] for ck in CAMS}

    wanted_topics = {"/alphasense/imu"} | set(topic_to_cam.keys())
    with Reader(bag_path) as reader:
        conns = [c for c in reader.connections if c.topic in wanted_topics]
        for conn, _, raw in reader.messages(connections=conns):
            if conn.topic == "/alphasense/imu":
                m = ts.deserialize_ros1(raw, conn.msgtype)
                imu_t_list.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)
                imu_a_list.append([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
                imu_w_list.append([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
            else:
                ck = topic_to_cam[conn.topic]
                m = ts.deserialize_ros1(raw, conn.msgtype)
                im = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width)
                mx, my, _ = remaps[ck]
                # Pre-smooth slightly before ~3x downsample to prevent moire
                im_sm = cv2.GaussianBlur(im, (3, 3), 0.7)
                cam_f_dict[ck].append(cv2.remap(im_sm, mx, my, cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
                cam_t_dict[ck].append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9)

    imu_t = np.array(imu_t_list, dtype=np.float64)
    imu_a = np.array(imu_a_list, dtype=np.float64)
    imu_w = np.array(imu_w_list, dtype=np.float64)
    imu_ord = np.argsort(imu_t)
    imu_t, imu_a, imu_w = imu_t[imu_ord], imu_a[imu_ord], imu_w[imu_ord]
    src_imu_hz = float(1.0 / np.median(np.diff(imu_t)))
    print(f"  {run_name}: IMU n={len(imu_t)} ({src_imu_hz:.1f}Hz), GT n={len(gt_t)} ({gt_t[-1]-gt_t[0]:.1f}s)")

    added = 0
    for ck in CAMS:
        cam_t = np.array(cam_t_dict[ck], dtype=np.float64)
        cam_frames = np.stack(cam_f_dict[ck], axis=0)
        ord_c = np.argsort(cam_t)
        cam_t = cam_t[ord_c]
        cam_frames = cam_frames[ord_c]
        cam_hz = float(1.0 / np.median(np.diff(cam_t)))
        _, _, T_cam_imu_src = remaps[ck]

        t_min = max(float(imu_t[0]), float(gt_t[0]), float(cam_t[0]))
        t_max = min(float(imu_t[-1]), float(gt_t[-1]), float(cam_t[-1]))
        spans = common.find_continuous_segments(gt_t, t_min, t_max, max_gap_s=0.25, min_dur_s=45.0)
        clips: list[tuple[float, float]] = []
        for a, b in spans:
            clips.extend(common.slice_non_overlapping_clips(a, b, target_clip_s=67.0, min_clip_s=45.0, max_clip_s=115.0))

        for c_idx, (t0, t1) in enumerate(clips):
            seed_base = abs(hash(f"hil_{run_name}_{ck}_{c_idx}")) % (2**31)
            rng_c = np.random.default_rng(seed_base)
            if cam_hz >= 17.0:
                sel_idx, frame_times = common.resample_20hz_indices(cam_t, t0, t1, rng_c)
                fps_out = 20.0
            else:
                sel_idx = np.where((cam_t >= t0) & (cam_t <= t1))[0]
                frame_times = (cam_t[sel_idx] - t0).astype(np.float64)
                fps_out = round(cam_hz, 3)
            if len(sel_idx) < 350:
                continue

            frames_cln = cam_frames[sel_idx]
            imu_out, gt_out = common.transform_imu_and_gt(
                imu_t=imu_t, imu_a=imu_a, imu_w=imu_w, src_imu_hz=src_imu_hz,
                gt_t=gt_t, gt_p_W_imusrc=gt_p, gt_q_W_imusrc_xyzw=gt_q,
                T_cam_imu_src=T_cam_imu_src, t0=t0, t1=t1,
            )

            idx_g = np.clip(np.searchsorted(gt_out[:, 0], imu_out[:200, 0]) - 1, 0, len(gt_out) - 1)
            g_mean = (common.q_xyzw_to_R(gt_out[idx_g, 4:8]) @ imu_out[:200, 1:4, None])[..., 0].mean(0)
            assert g_mean[2] > 6.5 and abs(g_mean[0]) < 3.5 and abs(g_mean[1]) < 3.5, (
                f"{run_name}/{ck} gravity check failed: {g_mean}"
            )

            # Use ShardWriter's tar writer directly when fps != 20.0 or monkeypatch? Just call helper cleanly:
            def _write_custom_fps(ep_id: str, fr: np.ndarray, dups: np.ndarray, is_deg: bool) -> None:
                nonlocal added
                import io, tarfile
                from dataclasses import asdict
                if writer.tf is None or writer.in_shard >= writer.max_episodes:
                    writer._open_next()
                cfg = common.make_real_config(ep_id, len(frame_times))
                cfg["frame_rate_hz"] = float(fps_out)
                mp4_b = encode_mp4_fps(fr, fps=fps_out)
                npz_b = common.make_npz_bytes(
                    frame_times=frame_times, imu=imu_out, ground_truth=gt_out,
                    T_body_camera=common.T_BODY_CAM_REAL, T_cam_imu=common.T_CAM_IMU_REAL,
                    intrinsics=(common.REAL_INTR_320["fx"], common.REAL_INTR_320["fy"], common.REAL_INTR_320["cx"], common.REAL_INTR_320["cy"]),
                    dup_indices=dups, config_dict=cfg,
                )
                for ext, data in [("mp4", mp4_b), ("npz", npz_b)]:
                    ti = tarfile.TarInfo(f"{ep_id}.{ext}")
                    ti.size = len(data)
                    writer.tf.addfile(ti, io.BytesIO(data))
                writer.in_shard += 1
                writer.metas.append(common.EpisodeMeta(
                    episode_id=ep_id, split=split, domain="real", source="hilti21", scene_id=scene_id,
                    duration_s=float(frame_times[-1] - frame_times[0]), frames=int(len(frame_times)),
                    is_degraded=is_deg, fov_deg=common.REAL_FOV_DEG, shard=writer.cur_rel,
                ))
                added += 1

            ep_cln = f"hil_{run_name}_{ck}_c{c_idx}_cln"
            _write_custom_fps(ep_cln, frames_cln, np.array([], dtype=np.int32), False)

            n_deg = 2 if split == "val" else 5
            for d_idx in range(n_deg):
                rng_d = np.random.default_rng(seed_base + 1000 + d_idx)
                f_deg, dups = common.degrade_clip(frames_cln, rng_d)
                ep_deg = f"hil_{run_name}_{ck}_c{c_idx}_d{d_idx}"
                _write_custom_fps(ep_deg, f_deg, dups, True)

        cam_f_dict[ck].clear()
    return added


if __name__ == "__main__":
    tok = get_token()
    os.environ["HF_HOME"] = str(HF_CACHE)
    META_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = META_DIR / "hilti21.jsonl"

    calib = yaml.safe_load(
        Path(hf_hub_download("Hilti-Research/hilti-slam-challenge-2021", "calibration.yaml", repo_type="dataset", token=tok)).read_text()
    )
    writer_tr = common.ShardWriter(OUT_ROOT, "train/real-hil", max_episodes=55)
    writer_va = common.ShardWriter(OUT_ROOT, "val/real-hil", max_episodes=55)

    for run_name, split, scene_id in RUNS:
        print(f"Downloading Hilti {run_name} ({split})...")
        bag_p = hf_hub_download("Hilti-Research/hilti-slam-challenge-2021", f"rosbags/{run_name}.bag", repo_type="dataset", token=tok)
        gt_p = hf_hub_download("Hilti-Research/hilti-slam-challenge-2021", f"ground_truth/{run_name}_imu.txt", repo_type="dataset", token=tok)
        w = writer_va if split == "val" else writer_tr
        try:
            n_add = process_hilti_run(run_name, split, scene_id, bag_p, gt_p, calib, w)
            print(f"  {run_name} ({split}): added {n_add} episodes")
        finally:
            _unlink_hf_blob(bag_p)
            print(f"  Cleaned cached {run_name}.bag")

    all_rows = writer_tr.close() + writer_va.close()
    with open(meta_out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DONE Hilti 2021: total={len(all_rows)} episodes -> {meta_out}")
