"""Real-like proxy episodes (r10): held-out stage-3 flights re-rendered on the REAL rig decoded by r8/r9.

    python mkeps3.py OUTDIR [--seed S] [--only NAME,...]        (WSL viobench venv)

Built on agents/exp/r9-realprobe2/mkeps2.py (its warp / IMU-synthesis helpers are imported unchanged):
  * source: flights of agents/sets/heldout_s3.txt (~/data/s3match; not in the net training list trainall4, not twin120,
    not v3val/v1val/val749). 24 flights: 14 rooms, 7 warehouse, 3 forest.
  * camera: real intrinsics (fx 215.175, fy 215.25, cx 159.5, cy 115.8 @ 320x240), every image re-projected from the
    source render with the camera ORIENTATION unchanged (mkeps2.make_maps: output pixel -> real-K ray -> source-K pixel),
    so images, GT and config are consistent; the 1 cm camera-IMU translation is in the config and in the IMU synthesis.
  * IMU: synthesized from the 200 Hz GT pose in the real IMU frame (R_cam_imu rotvec [2.20717, -2.22098, 0.01151], IMU x
    up), + bias + white noise (gyro 0.015-0.04, accel 0.08-0.20 per sample), then a zero-phase (forward-backward)
    2nd-order Butterworth low-pass at 20 Hz -> sample-difference sigma ~0.002-0.006 / 0.01-0.03 (real: 0.004-0.011 /
    0.026-0.076, lower bounds).
  * images: Gaussian blur sigma 0.8-1.2, darkening gain 0.62-0.85 and radial vignetting (corner/centre 0.55-0.9).
  * repeated (dropped) frames: 0-12 per episode, as singles or pairs (frame i shows frame i-1's image).
  * starts: cropped mid-flight (start offset 0-300 frames), so most episodes start moving.
  * length: real-like 526-1100 frames (26-55 s). NOT stitched (stitching two flights jumps the GT pose), so the 66-120 s
    real lengths are not represented.
Frames are stored 2x pixel-replicated at 640x480 so viobench's INTER_AREA downscale returns the exact 320x240 image.
"""
import dataclasses
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r9-realprobe2")
import mkeps2 as M  # noqa: E402
from viobench.tools.datasets.episode import FrameSequence  # noqa: E402
from viobench.tools.datasets.storage import read_episode, write_episode  # noqa: E402
from viobench.tools.geometry import matrices_to_poses, poses_to_matrices, rotation_vectors  # noqa: E402

SETS = "/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/sets/heldout_s3.txt"
W, H = M.W, M.H


def segment(e, s0, nfr, p, rng):
    """frames s0 .. s0+nfr-1 of flight e on the real rig (IMU synthesized from GT, as mkeps2.segment)."""
    ft = e.frame_times[s0:s0 + nfr]
    gt = e.ground_truth
    tg = gt[:, 0]
    T_wb = poses_to_matrices(gt[:, 1:8])
    T_wc = T_wb @ e.T_body_camera
    T_wi = T_wc @ M.T_cam_imu_real()
    R, pos = T_wi[:, :3, :3], T_wi[:, :3, 3]
    hz = 1.0 / np.median(np.diff(tg))
    w = np.zeros((len(tg), 3))
    w[1:-1] = rotation_vectors(np.swapaxes(R[:-2], 1, 2) @ R[2:]) * hz / 2
    w[0], w[-1] = w[1], w[-2]
    acc_w = np.zeros((len(tg), 3))
    acc_w[1:-1] = (pos[2:] - 2 * pos[1:-1] + pos[:-2]) * hz * hz
    acc_w[0], acc_w[-1] = acc_w[1], acc_w[-2]
    f_b = np.einsum("nji,nj->ni", R, acc_w - M.G_W)
    sel = (e.imu[:, 0] > ft[0] - 0.05 - 1e-9) & (e.imu[:, 0] <= ft[-1] + 1e-6)
    ti = e.imu[sel, 0]
    pad = 400  # filter on a padded window so the zero-phase filter has no edge transient inside the episode
    i0, i1 = np.searchsorted(e.imu[:, 0], ti[0]), np.searchsorted(e.imu[:, 0], ti[-1]) + 1
    tp = e.imu[max(0, i0 - pad):min(len(e.imu), i1 + pad), 0]
    gyr = np.stack([np.interp(tp, tg, w[:, a]) for a in range(3)], 1)
    acc = np.stack([np.interp(tp, tg, f_b[:, a]) for a in range(3)], 1)
    gyr += np.array(p["gbias"]) + rng.normal(0, p["gsig"], gyr.shape)
    acc += np.array(p["abias"]) + rng.normal(0, p["asig"], acc.shape)
    b, a = M.butter2(p["lp"], 200.0)
    for arr in (gyr, acc):
        for c in range(3):
            y = M.lfilter(b, a, arr[:, c])
            arr[:, c] = M.lfilter(b, a, y[::-1])[::-1]
    k0 = np.searchsorted(tp, ti[0])
    imu = np.concatenate([ti[:, None], acc[k0:k0 + len(ti)], gyr[k0:k0 + len(ti)]], 1)
    gsel = (tg >= ft[0] - 0.2) & (tg <= ft[-1] + 0.2)
    gtn = np.concatenate([tg[gsel, None], matrices_to_poses(T_wi[gsel])], 1)
    return ft, imu, gtn


def vignette(gain, corner):
    u, v = np.meshgrid(np.arange(W) - (W - 1) / 2, np.arange(H) - (H - 1) / 2)
    r2 = (u * u + v * v) / ((W - 1) ** 2 / 4 + (H - 1) ** 2 / 4)
    return (gain * (1 - (1 - corner) * r2)).astype(np.float32)[:, :, None]


def render(e, j, p, vig, maps):
    mx, my = maps
    img = cv2.remap(e.frames[j], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img = cv2.GaussianBlur(img, (0, 0), p["blur"])
    img = np.clip(img.astype(np.float32) * vig + 0.5, 0, 255).astype(np.uint8)
    return np.repeat(np.repeat(img, 2, 0), 2, 1)


def build(name, e, s0, n, p, out, seed):
    rng = np.random.default_rng(seed)
    ft, imu, gt = segment(e, s0, n, p, rng)
    src = [s0 + j for j in range(n)]
    for d in p["dup_at"]:
        src[d] = src[d - 1]
    vig = vignette(p["gain"], p["corner"])
    maps = M.make_maps(e, 0.0, 0.0, None, None)
    frames = FrameSequence(lambda i: render(e, src[i], p, vig, maps), n, (2 * H, 2 * W, 3), np.uint8, None)
    T_ci = M.T_cam_imu_real()
    T_ic = np.linalg.inv(T_ci)
    config = {**e.config, "episode": {**e.config["episode"], "num_frames": n, "name": name},
              "camera": {**e.config["camera"], "fx": M.REAL["fx"] * 2, "fy": M.REAL["fy"] * 2,
                         "cx": (M.REAL["cx"] + 0.5) * 2 - 0.5, "cy": (M.REAL["cy"] + 0.5) * 2 - 0.5,
                         "horizontal_fov_degrees": 73.2},
              "imu": {**e.config.get("imu", {}), "T_imu_cam": T_ic.reshape(-1).tolist(), "T_cam_imu": T_ci.reshape(-1).tolist()}}
    ep = dataclasses.replace(e, name=name, config=config, frame_times=ft, frames=frames, imu=imu, ground_truth=gt,
                             T_body_camera=T_ic, meta={k: v for k, v in e.meta.items() if k not in ("hash", "path")})
    ep.check_consistency()
    path = os.path.join(out, name + ".zip")
    write_episode(ep, path)
    return path


def plan(seed):
    ids = [l.strip() for l in open(SETS) if l.strip() and not l.startswith("#")]
    ro = [i for i in ids if "-ro-" in i]
    wa = [i for i in ids if "-wa-" in i]
    fo = [i for i in ids if "-fo-" in i]
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(ro, 14, replace=False)) + list(rng.choice(wa, 7, replace=False)) + list(rng.choice(fo, 3, replace=False))
    real_n = [2400, 1170, 1397, 802, 2332, 579, 968, 783, 1314, 2400, 531, 682, 590]
    eps = {}
    for k, fid in enumerate(pick):
        s0 = int(rng.choice([0, 0, 40, 100, 200, 300]))
        n = int(min(real_n[k % 13], 1200 - s0, 1100))
        nd = int(rng.integers(0, 13)) if k % 4 else 0
        dup = set()
        while len(dup) < nd:
            d = int(rng.integers(20, n - 2))
            dup.add(d)
            if rng.random() < 0.35 and len(dup) < nd:
                dup.add(d + 1)   # a pair
        p = {"gsig": float(rng.uniform(0.015, 0.04)), "asig": float(rng.uniform(0.08, 0.2)), "lp": 20.0,
             "gbias": list(rng.uniform(-0.012, 0.012, 3)), "abias": list(rng.uniform(-0.06, 0.06, 3)),
             "blur": float(rng.uniform(0.8, 1.2)), "gain": float(rng.uniform(0.62, 0.85)), "corner": float(rng.uniform(0.55, 0.9)),
             "dup_at": sorted(dup)}
        eps[f"rp{seed}_{k:02d}_{fid.split('-')[1]}_{n}"] = (fid, s0, n, p)
    return eps


def plan_stress(seed):
    """gyro-bias stress set (coordinator fix g): 8 full-length flights (up to 60 s; no 120 s, see header), moving starts,
    one gyro-bias axis at +-0.025..0.035 rad/s (above the base clamp 0.021), cycling IMU y (pitch), x (up = yaw), z."""
    ids = [l.strip() for l in open(SETS) if l.strip() and not l.startswith("#")]
    rng = np.random.default_rng(seed)
    pick = list(rng.choice([i for i in ids if "-ro-" in i], 4, replace=False)) + list(rng.choice([i for i in ids if "-wa-" in i], 3, replace=False))         + list(rng.choice([i for i in ids if "-fo-" in i], 1, replace=False))
    eps = {}
    for k, fid in enumerate(pick):
        s0 = int([0, 100, 200, 60][k % 4])
        n = 1200 - s0
        gb = rng.uniform(-0.008, 0.008, 3)
        gb[[1, 0, 2][k % 3]] = rng.choice([-1, 1]) * rng.uniform(0.025, 0.035)
        dup = sorted(set(int(v) for v in rng.integers(20, n - 2, int(rng.integers(0, 9)))))
        p = {"gsig": float(rng.uniform(0.015, 0.04)), "asig": float(rng.uniform(0.08, 0.2)), "lp": 20.0,
             "gbias": list(gb), "abias": list(rng.uniform(-0.06, 0.06, 3)),
             "blur": float(rng.uniform(0.8, 1.2)), "gain": float(rng.uniform(0.62, 0.85)), "corner": float(rng.uniform(0.55, 0.9)),
             "dup_at": dup}
        eps[f"rs{seed}_{k:02d}_{fid.split('-')[1]}_{n}"] = (fid, s0, n, p)
    return eps


if __name__ == "__main__":
    out = sys.argv[1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 10
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    os.makedirs(out, exist_ok=True)
    tp = os.path.join(out, "truth.json")
    truth = json.load(open(tp)) if os.path.exists(tp) else {}
    P = plan_stress(seed) if "--stress" in sys.argv else plan(seed)
    for i, (name, (fid, s0, n, p)) in enumerate(P.items()):
        if only and name not in only:
            continue
        e = read_episode(os.path.expanduser(f"~/data/s3match/{fid}.zip"))
        path = build(name, e, s0, n, p, out, seed=1000 * seed + i)
        truth[name] = {"src": fid, "s0": s0, "N": n, **p}
        json.dump(truth, open(tp, "w"), indent=1, default=float)
        print(name, fid, s0, n, len(p["dup_at"]), flush=True)
