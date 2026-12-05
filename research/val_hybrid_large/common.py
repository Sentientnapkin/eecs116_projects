"""Shared utilities for streaming hybrid VIOBench dataset generation and tar packing."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

REAL_INTR_320 = {
    "width": 320,
    "height": 240,
    "fx": 215.175,
    "fy": 215.25,
    "cx": 159.5,
    "cy": 115.8,
}
REAL_FOV_DEG = float(2.0 * np.degrees(np.arctan(160.0 / REAL_INTR_320["fx"])))

RV_REAL = np.array([2.20717, -2.22098, 0.01151], dtype=np.float64)
R_CAM_IMU_REAL, _ = cv2.Rodrigues(RV_REAL)
T_CB_REAL_T = np.array([0.0, 0.0, -0.01], dtype=np.float64)

T_CAM_IMU_REAL = np.eye(4, dtype=np.float64)
T_CAM_IMU_REAL[:3, :3] = R_CAM_IMU_REAL
T_CAM_IMU_REAL[:3, 3] = T_CB_REAL_T
T_BODY_CAM_REAL = np.linalg.inv(T_CAM_IMU_REAL)

DEFAULT_REAL_IMU_NOISE = {
    "rate_hz": 200.0,
    "accel_noise_std": 0.045,
    "gyro_noise_std": 0.007,
    "accel_bias_init_max": 0.2,
    "gyro_bias_init_max": 0.02,
    "accel_bias_random_walk": 0.001,
    "gyro_bias_random_walk": 0.0006,
    "gravity": [0.0, 0.0, -9.81],
}


@dataclass
class EpisodeMeta:
    episode_id: str
    split: str          # "train" | "val"
    domain: str         # "real" | "synth"
    source: str         # "euroc" | "tumvi" | "uzh_fpv" | "hilti21" | "stage3" | "val749"
    scene_id: str       # leakage-grouping unit (e.g. flight / building / room)
    duration_s: float
    frames: int
    is_degraded: bool
    fov_deg: float
    shard: str


def q_xyzw_to_R(q: np.ndarray) -> np.ndarray:
    """Convert (..., 4) xyzw quaternions to (..., 3, 3) rotation matrices."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def R_to_q_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to (N, 4) unit xyzw quaternions."""
    out = np.empty((R.shape[0], 4), dtype=np.float64)
    for i in range(R.shape[0]):
        m = R[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = 2.0 * np.sqrt(tr + 1.0)
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        n = np.linalg.norm(q)
        out[i] = q / n if n > 0 else np.array([0.0, 0.0, 0.0, 1.0])
    return out


def butter2_lpf(fc: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order Butterworth IIR coefficients (b, a) via bilinear transform."""
    ita = 1.0 / np.tan(np.pi * fc / fs)
    q = np.sqrt(2.0)
    b0 = 1.0 / (1.0 + q * ita + ita * ita)
    b = np.array([b0, 2.0 * b0, b0], dtype=np.float64)
    a = np.array([1.0, 2.0 * (1.0 - ita * ita) * b0, (1.0 - q * ita + ita * ita) * b0], dtype=np.float64)
    return b, a


def _filter_2nd(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    y = np.empty_like(x)
    y[0] = x[0]
    if len(x) > 1:
        y[1] = b[0] * x[1] + b[1] * x[0] - a[1] * y[0] + b[2] * x[0] - a[2] * y[0]
    for i in range(2, len(x)):
        y[i] = b[0] * x[i] + b[1] * x[i - 1] + b[2] * x[i - 2] - a[1] * y[i - 1] - a[2] * y[i - 2]
    return y


def filtfilt2(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Zero-phase forward-backward 2nd-order LPF along axis 0."""
    if len(x) < 12:
        return x.copy()
    pad = min(30, len(x) - 1)
    top = 2.0 * x[0:1] - x[pad:0:-1]
    bot = 2.0 * x[-1:] - x[-2:-pad - 2:-1]
    xp = np.concatenate([top, x, bot], axis=0)
    yf = _filter_2nd(xp, b, a)
    yb = _filter_2nd(yf[::-1], b, a)[::-1]
    return yb[pad:pad + len(x)]


def build_remap(
    intr: tuple[float, float, float, float],
    dist_coeffs: Iterable[float],
    dist_model: str,
    src_wh: tuple[int, int] | None = None,
    dst_wh: tuple[int, int] = (320, 240),
    dst_intr: dict = REAL_INTR_320,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build float32 cv2.remap maps from arbitrary pinhole/fisheye camera to dst 320x240 pinhole."""
    w_d, h_d = dst_wh
    u = np.arange(w_d, dtype=np.float64)
    v = np.arange(h_d, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    X = (uu - dst_intr["cx"]) / dst_intr["fx"]
    Y = (vv - dst_intr["cy"]) / dst_intr["fy"]
    Z = np.ones_like(X)
    pts = np.stack([X / Z, Y / Z, np.ones_like(Z)], axis=-1).reshape(-1, 1, 3)

    fx, fy, cx, cy = [float(x) for x in intr]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.array(list(dist_coeffs), dtype=np.float64)
    dm = dist_model.lower()
    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)

    if any(k in dm for k in ("equidistant", "kannala", "fisheye")):
        d4 = np.zeros(4, dtype=np.float64)
        d4[:min(4, len(d))] = d[:min(4, len(d))]
        proj, _ = cv2.fisheye.projectPoints(pts, rvec, tvec, K, d4)
    else:
        d_use = d if len(d) in (4, 5, 8) else np.pad(d, (0, max(0, 4 - len(d))))[:4]
        proj, _ = cv2.projectPoints(pts, rvec, tvec, K, d_use)

    uv = proj.reshape(h_d, w_d, 2)
    mx = uv[..., 0].astype(np.float32)
    my = uv[..., 1].astype(np.float32)
    frac_valid = 1.0
    if src_wh is not None:
        sw, sh = src_wh
        valid = (mx >= 0.0) & (mx <= sw - 1.0) & (my >= 0.0) & (my <= sh - 1.0)
        frac_valid = float(valid.mean())
    return mx, my, frac_valid


def find_continuous_segments(
    gt_t: np.ndarray,
    t_min_bound: float,
    t_max_bound: float,
    max_gap_s: float = 0.2,
    min_dur_s: float = 35.0,
) -> list[tuple[float, float]]:
    """Return continuous [t0, t1] time spans within GT/IMU/cam bounds with no GT gaps > max_gap_s."""
    mask = (gt_t >= t_min_bound) & (gt_t <= t_max_bound)
    ts = gt_t[mask]
    if len(ts) < 10:
        return []
    gaps = np.where(np.diff(ts) > max_gap_s)[0]
    starts = np.concatenate([[0], gaps + 1])
    ends = np.concatenate([gaps, [len(ts) - 1]])
    spans = []
    for s, e in zip(starts, ends):
        a, b = float(ts[s]), float(ts[e])
        # Keep 0.15s margin at ends for 200Hz IMU window interpolation
        a += 0.15
        b -= 0.15
        if b - a >= min_dur_s:
            spans.append((a, b))
    return spans


def slice_non_overlapping_clips(
    t_start: float,
    t_end: float,
    target_clip_s: float = 75.0,
    min_clip_s: float = 35.0,
    max_clip_s: float = 120.0,
) -> list[tuple[float, float]]:
    """Split a continuous segment into non-overlapping [60..120s] (or >=35s if short) clips."""
    dur = t_end - t_start
    if dur < min_clip_s:
        return []
    if dur <= max_clip_s:
        return [(t_start, t_end)]
    n = max(2, int(round(dur / target_clip_s)))
    step = dur / n
    while step > max_clip_s:
        n += 1
        step = dur / n
    while step < min_clip_s and n > 1:
        n -= 1
        step = dur / n
    return [(t_start + i * step, t_start + (i + 1) * step) for i in range(n)]


def transform_imu_and_gt(
    imu_t: np.ndarray,
    imu_a: np.ndarray,
    imu_w: np.ndarray,
    src_imu_hz: float,
    gt_t: np.ndarray,
    gt_p_W_imusrc: np.ndarray,
    gt_q_W_imusrc_xyzw: np.ndarray,
    T_cam_imu_src: np.ndarray,
    t0: float,
    t1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """LPF + resample IMU to 200Hz and transform IMU+GT into the unified r8/r9 real rig frame.

    Returned timestamps are relative to t0 (with [-0.1, dur+0.1] safety margin).
    """
    margin = 0.12
    im_mask = (imu_t >= t0 - 0.5) & (imu_t <= t1 + 0.5)
    t_raw = imu_t[im_mask]
    a_raw = imu_a[im_mask].astype(np.float64)
    w_raw = imu_w[im_mask].astype(np.float64)

    # Zero-phase 28 Hz Butterworth LPF at source rate (or 200Hz)
    fs = float(src_imu_hz)
    if fs > 60.0:
        b, a = butter2_lpf(28.0, fs)
        a_lp = filtfilt2(a_raw, b, a)
        w_lp = filtfilt2(w_raw, b, a)
    else:
        a_lp, w_lp = a_raw, w_raw

    # Resample uniformly at 200 Hz over [t0 - margin, t1 + margin]
    grid_t = np.arange(t0 - margin, t1 + margin + 1e-6, 0.005, dtype=np.float64)
    a_200 = np.stack([np.interp(grid_t, t_raw, a_lp[:, k]) for k in range(3)], axis=-1)
    w_200 = np.stack([np.interp(grid_t, t_raw, w_lp[:, k]) for k in range(3)], axis=-1)

    R_cam_imu_src = T_cam_imu_src[:3, :3]
    R_real_src = R_CAM_IMU_REAL.T @ R_cam_imu_src

    a_real = a_200 @ R_real_src.T
    w_real = w_200 @ R_real_src.T
    imu_out = np.column_stack([grid_t - t0, a_real, w_real]).astype(np.float64)

    gt_mask = (gt_t >= t0 - margin) & (gt_t <= t1 + margin)
    tg = gt_t[gt_mask] - t0
    pg = gt_p_W_imusrc[gt_mask]
    qg = gt_q_W_imusrc_xyzw[gt_mask]

    R_W_imusrc = q_xyzw_to_R(qg)
    R_W_imureal = R_W_imusrc @ R_real_src.T
    T_imusrc_cam = np.linalg.inv(T_cam_imu_src)
    p_W_cam = pg + np.einsum("nij,j->ni", R_W_imusrc, T_imusrc_cam[:3, 3])
    p_W_imureal = p_W_cam - np.einsum("nij,j->ni", R_W_imureal, T_BODY_CAM_REAL[:3, 3])
    q_W_imureal = R_to_q_xyzw(R_W_imureal)
    gt_out = np.column_stack([tg, p_W_imureal, q_W_imureal]).astype(np.float64)
    return imu_out, gt_out


def resample_20hz_indices(cam_t: np.ndarray, t0: float, t1: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample closest source image indices along ~20 Hz with realistic +-1.2ms jitter."""
    dur = t1 - t0
    n_target = int(np.floor(dur * 20.0)) + 1
    base_t = t0 + np.arange(n_target, dtype=np.float64) * 0.05
    jitter = rng.normal(0.0, 0.0012, size=n_target)
    jitter[0] = 0.0
    q_t = np.clip(base_t + np.clip(jitter, -0.004, 0.004), t0, t1)
    idx = np.searchsorted(cam_t, q_t)
    idx = np.clip(idx, 0, len(cam_t) - 1)
    # Pick closer between idx and idx-1
    prev = np.maximum(idx - 1, 0)
    choose_prev = np.abs(cam_t[prev] - q_t) < np.abs(cam_t[idx] - q_t)
    sel = np.where(choose_prev, prev, idx)
    # Deduplicate consecutive identical indices when source fps >= 20
    keep = np.concatenate([[True], np.diff(sel) > 0])
    sel = sel[keep]
    times = (cam_t[sel] - t0).astype(np.float64)
    return sel, times


def degrade_clip(frames: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Apply real-rig photometrics (Y in [65, 93], blur 0.25-0.40, vignette 0.48-0.88, 0-12 drops)."""
    n, h, w = frames.shape
    target_y = float(rng.uniform(65.0, 93.0))
    sigma_blur = float(rng.uniform(0.25, 0.45))
    edge_gain = float(rng.uniform(0.48, 0.88))
    noise_std = float(rng.uniform(0.8, 2.2))

    # Build radial vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - (w - 1) * 0.5) / (w * 0.5)
    yn = (yy - (h - 1) * 0.5) / (h * 0.5)
    r2 = np.clip((xn * xn + yn * yn) * 0.5, 0.0, 1.0)
    vig = (1.0 - (1.0 - edge_gain) * r2).astype(np.float32)

    cur_mean = float(np.mean(frames[::max(1, n // 20)]))
    scale = target_y / max(cur_mean, 12.0)
    scale = float(np.clip(scale, 0.35, 1.65))

    out = np.empty_like(frames)
    ksize = 3
    for i in range(n):
        im = frames[i].astype(np.float32) * scale * vig
        im = cv2.GaussianBlur(im, (ksize, ksize), sigma_blur)
        if noise_std > 0:
            im = im + rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
        out[i] = np.clip(np.rint(im), 0, 255).astype(np.uint8)

    n_dup = int(rng.integers(0, 13))
    dup_indices = np.array([], dtype=np.int32)
    if n_dup > 0 and n > 25:
        choices = rng.choice(np.arange(10, n), size=min(n_dup, n - 10), replace=False)
        dup_indices = np.sort(choices).astype(np.int32)
        for idx in dup_indices:
            out[idx] = out[idx - 1]
    return out, dup_indices


SEB_ROOT = Path("/data/backups/rganapa/Sebastian")
SEB_TMP = SEB_ROOT / "tmp"
SEB_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(SEB_TMP)


def encode_mp4_bytes(frames: np.ndarray, fps: float = 20.0) -> bytes:
    """Encode (N, 240, 320) uint8 frames into CRF-10 grayscale MP4 (yuv444p) bytes."""
    import tempfile

    n, h, w = frames.shape
    assert (w, h) == (320, 240), f"Expected 320x240, got {w}x{h}"
    SEB_TMP.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(SEB_TMP), delete=True) as tf:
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


def make_npz_bytes(
    frame_times: np.ndarray,
    imu: np.ndarray,
    ground_truth: np.ndarray,
    T_body_camera: np.ndarray,
    T_cam_imu: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    dup_indices: np.ndarray,
    config_dict: dict,
) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        frame_times=np.asarray(frame_times, dtype=np.float64),
        imu=np.asarray(imu, dtype=np.float64),
        ground_truth=np.asarray(ground_truth, dtype=np.float64),
        T_body_camera=np.asarray(T_body_camera, dtype=np.float64),
        T_cam_imu=np.asarray(T_cam_imu, dtype=np.float64),
        intrinsics=np.asarray(intrinsics, dtype=np.float64),
        dup_indices=np.asarray(dup_indices, dtype=np.int32),
        config_json=np.array(json.dumps(config_dict)),
    )
    return buf.getvalue()


class ShardWriter:
    """Streams encoded episodes directly into rolling ~max_episodes .tar shards and tracks metadata."""

    def __init__(self, root_dir: Path, rel_prefix: str, max_episodes: int = 55):
        self.root_dir = Path(root_dir)
        self.rel_prefix = rel_prefix  # e.g. "train/real" -> "train/real-0000.tar"
        self.max_episodes = max_episodes
        self.shard_idx = 0
        self.in_shard = 0
        self.tf: tarfile.TarFile | None = None
        self.cur_rel: str = ""
        self.metas: list[EpisodeMeta] = []

    def _open_next(self) -> None:
        if self.tf is not None:
            self.tf.close()
        self.cur_rel = f"{self.rel_prefix}-{self.shard_idx:04d}.tar"
        out_path = self.root_dir / self.cur_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tf = tarfile.open(out_path, "w")
        self.shard_idx += 1
        self.in_shard = 0

    def add_episode(
        self,
        ep_id: str,
        split: str,
        domain: str,
        source: str,
        scene_id: str,
        frames: np.ndarray,
        frame_times: np.ndarray,
        imu: np.ndarray,
        ground_truth: np.ndarray,
        T_body_camera: np.ndarray,
        T_cam_imu: np.ndarray,
        intrinsics: tuple[float, float, float, float],
        dup_indices: np.ndarray,
        config_dict: dict,
        is_degraded: bool,
        fov_deg: float,
    ) -> EpisodeMeta:
        if self.tf is None or self.in_shard >= self.max_episodes:
            self._open_next()

        mp4_b = encode_mp4_bytes(frames, fps=20.0)
        npz_b = make_npz_bytes(
            frame_times=frame_times,
            imu=imu,
            ground_truth=ground_truth,
            T_body_camera=T_body_camera,
            T_cam_imu=T_cam_imu,
            intrinsics=intrinsics,
            dup_indices=dup_indices,
            config_dict=config_dict,
        )
        for ext, data in [("mp4", mp4_b), ("npz", npz_b)]:
            ti = tarfile.TarInfo(f"{ep_id}.{ext}")
            ti.size = len(data)
            self.tf.addfile(ti, io.BytesIO(data))

        self.in_shard += 1
        meta = EpisodeMeta(
            episode_id=ep_id,
            split=split,
            domain=domain,
            source=source,
            scene_id=scene_id,
            duration_s=float(frame_times[-1] - frame_times[0]),
            frames=int(len(frame_times)),
            is_degraded=bool(is_degraded),
            fov_deg=float(fov_deg),
            shard=self.cur_rel,
        )
        self.metas.append(meta)
        return meta

    def close(self) -> list[dict]:
        if self.tf is not None:
            self.tf.close()
            self.tf = None
        return [asdict(m) for m in self.metas]


def make_real_config(ep_id: str, num_frames: int) -> dict:
    return {
        "width": 320,
        "height": 240,
        "fx": REAL_INTR_320["fx"],
        "fy": REAL_INTR_320["fy"],
        "cx": REAL_INTR_320["cx"],
        "cy": REAL_INTR_320["cy"],
        "frame_rate_hz": 20.0,
        "num_frames": int(num_frames),
        "T_cam_imu": T_CAM_IMU_REAL.tolist(),
        "T_body_camera": T_BODY_CAM_REAL.tolist(),
        "imu": DEFAULT_REAL_IMU_NOISE,
        "episode_name": ep_id,
    }
