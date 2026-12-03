"""Local test episodes that mimic the real ones (lengths 531..2400, odd camera configs, gray, dropped frames).

    python mkeps.py OUTDIR          (WSL viobench venv)

Sources: ~/data/ho240 flights (holdout, not twin120). Each output is a valid episode zip; viobench evaluate runs on it.
"""
import dataclasses
import glob
import os
import sys

import numpy as np

from viobench.tools.datasets.episode import FrameSequence
from viobench.tools.datasets.storage import read_episode, write_episode

OUT = sys.argv[1]
SRC = sorted(glob.glob(os.path.expanduser("~/data/ho240/*.zip")))


def frames_of(eps_idx):
    """[(episode, frame index)] map -> FrameSequence (copies the PNGs)."""
    def load(i):
        e, j = eps_idx[i]
        return e.frames[j]

    def enc(i):
        e, j = eps_idx[i]
        return e.frames.encoded(j)
    shape = eps_idx[0][0].frames.frame_shape
    return FrameSequence(load, len(eps_idx), shape, np.uint8, enc)


def build(parts, name, cam=None, T_bc=None, gray=False, dup_at=()):
    """parts: [(episode, n_frames)], concatenated in time. cam: (fx, fy, cx, cy) at 320x240."""
    base = parts[0][0]
    times, imu, gt, idx = [], [], [], []
    t_end = None
    for e, n in parts:
        ft = e.frame_times[:n]
        shift = 0.0 if t_end is None else (t_end + 0.05) - ft[0]
        lo = ft[0] - 0.05 - 1e-9
        im = e.imu[(e.imu[:, 0] > lo) & (e.imu[:, 0] <= ft[-1] + 1e-6)].copy()
        g = e.ground_truth[(e.ground_truth[:, 0] >= lo - 0.1) & (e.ground_truth[:, 0] <= ft[-1] + 0.1)].copy()
        im[:, 0] += shift; g[:, 0] += shift
        if t_end is not None:
            im = im[im[:, 0] > imu[-1][-1, 0] + 1e-9]
            g = g[g[:, 0] > gt[-1][-1, 0] + 1e-9]
        times.append(ft + shift); imu.append(im); gt.append(g)
        idx += [(e, j) for j in range(n)]
        t_end = ft[-1] + shift
    for d in dup_at:  # a dropped frame: repeat the previous one
        idx[d] = idx[d - 1]
    frames = frames_of(idx)
    config = {**base.config, "episode": {**base.config["episode"], "num_frames": len(idx)}}
    if gray:
        rgb = frames
        frames = FrameSequence(lambda i: (rgb[i].astype(np.float32) @ [0.299, 0.587, 0.114]).round().astype(np.uint8),
                               len(idx), rgb.frame_shape[:2], np.uint8, None)
        config["image"] = {**config["image"], "channels": 1}
    if cam is not None:
        fx, fy, cx, cy = cam
        config["camera"] = {**config["camera"], "fx": fx * 2, "fy": fy * 2, "cx": (cx + 0.5) * 2 - 0.5, "cy": (cy + 0.5) * 2 - 0.5}
    T = base.T_body_camera if T_bc is None else T_bc
    config["imu"] = {**config["imu"], "T_imu_cam": T.reshape(-1).tolist(), "T_cam_imu": np.linalg.inv(T).reshape(-1).tolist()}
    ep = dataclasses.replace(base, name=name, config=config, frame_times=np.concatenate(times), frames=frames,
                             imu=np.concatenate(imu), ground_truth=np.concatenate(gt), T_body_camera=T,
                             meta={k: v for k, v in base.meta.items() if k not in ("hash", "path")})
    path = os.path.join(OUT, name + ".zip")
    write_episode(ep, path)
    print(name, len(idx), "frames", path)


def tilted(deg_x, deg_y, t):
    """default camera mount, then extra rotation in camera axes, plus a translation (camera origin in IMU axes)"""
    T0 = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
    a, b = np.radians(deg_x), np.radians(deg_y)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    R = T0[:3, :3] @ Rx @ Ry
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


os.makedirs(OUT, exist_ok=True)
E = {i: read_episode(SRC[i]) for i in (5, 150, 60, 170, 99)}
build([(E[5], 1200)], "v_1200_syn")
build([(E[150], 683)], "v_683_real", cam=(214.4, 216.9, 161.3, 118.2), T_bc=tilted(-20, 7, [0.03, 0.06, -0.09]))
build([(E[60], 531)], "v_531_real", cam=(216.0, 213.5, 157.0, 124.0), T_bc=tilted(8, -15, [-0.04, 0.0, 0.1]))
build([(E[170], 1200), (E[99], 1200)], "v_2400_real", cam=(215.5, 215.5, 163.0, 117.0), T_bc=tilted(-35, 2, [0.02, 0.02, 0.05]))
