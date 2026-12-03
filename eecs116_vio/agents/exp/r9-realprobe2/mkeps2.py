"""Real-rig test episodes with KNOWN injected effects, for calibrating the r9 probe.

    python mkeps2.py OUTDIR [--only NAME,...] [--check]      (WSL viobench venv)

Sources: ~/data/ho240 holdout flights (not twin120). Each episode emulates the real rig decoded by r8:
  * camera: real intrinsics (fx 215.175, fy 215.25, cx 159.5, cy 115.8 at 320x240) by re-projecting the source render
    (a ~2.1x zoomed centre crop, like the real soft images), pinhole config;
  * IMU mount: real R_cam_imu (rotvec [2.20717, -2.22098, 0.01151], IMU x up), t_cam_imu (0, 0, -0.01); the IMU stream
    is SYNTHESIZED from the 200 Hz ground-truth pose (no simulator noise), so every effect below is exact:
  * injected: IMU time offset dt (gyro/accel stamped t carry the truth at t - dt, i.e. the IMU lags by dt), gyro scale,
    IMU low-pass (zero-phase or causal) / linear interpolation from 62.5 or 100 Hz, white noise + bias;
    rolling shutter (row v seen at t + rho*(v/240 - 0.5), rotation-only, GT angular velocity), radial distortion k1
    (x_d = x_u (1 + k1 r_u^2), config stays pinhole), JPEG quality q, 2x upscaling (160x120 -> 320x240),
    repeated (dropped) frames.
Frames are produced at 320x240 and stored 2x pixel-replicated at 640x480, so viobench's INTER_AREA downscale returns
exactly the 320x240 image. The injected values are written to OUTDIR/truth.json.
"""
import dataclasses
import glob
import json
import os
import sys

import cv2
import numpy as np

from viobench.tools.datasets.episode import FrameSequence
from viobench.tools.datasets.storage import read_episode, write_episode
from viobench.tools.geometry import interpolate_poses, matrices_to_poses, poses_to_matrices, rotation_vectors

SRC = sorted(glob.glob(os.path.expanduser("~/data/ho240/*.zip")))
W, H = 320, 240
REAL = dict(fx=215.175, fy=215.25, cx=159.5, cy=115.8)
RV_REAL = np.array([2.20717, -2.22098, 0.01151])
T_CI_T = np.array([0.0, 0.0, -0.01])
G_W = np.array([0.0, 0.0, -9.81])


def rodrigues(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-15:
        return np.eye(3)
    k = rv / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def T_cam_imu_real():
    T = np.eye(4)
    T[:3, :3] = rodrigues(RV_REAL)
    T[:3, 3] = T_CI_T
    return T


def exp_batch(rv):
    """(n,3) rotation vectors -> (n,3,3)"""
    th = np.linalg.norm(rv, axis=1)[:, None, None]
    k = rv / np.maximum(th[:, :, 0], 1e-15)
    Kx = np.zeros((len(rv), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    return np.eye(3)[None] + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def butter2(fc, fs):
    """2nd-order Butterworth low-pass (bilinear transform) coefficients"""
    K = np.tan(np.pi * fc / fs)
    q = np.sqrt(2.0)
    n = K * K / (1 + q * K + K * K)
    b = np.array([n, 2 * n, n])
    a = np.array([1, 2 * (K * K - 1) / (1 + q * K + K * K), (1 - q * K + K * K) / (1 + q * K + K * K)])
    return b, a


def lfilter(b, a, x):
    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = x[0] * 0 + x[0]  # start at steady state of the first value
    y1 = y2 = x[0]
    for i in range(len(x)):
        y[i] = b[0] * x[i] + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1, y2, y1 = x1, x[i], y1, y[i]
    return y


def segment(e, nfr, p, rng, t_shift):
    """One source flight -> (frame_times, imu, gt, frame loader list) on the real rig with the effects in p."""
    ft = e.frame_times[:nfr]
    gt = e.ground_truth
    tg = gt[:, 0]
    T_wb = poses_to_matrices(gt[:, 1:8])
    T_wc = T_wb @ e.T_body_camera
    T_wi = T_wc @ T_cam_imu_real()          # the new (real-rig) IMU pose
    R, pos = T_wi[:, :3, :3], T_wi[:, :3, 3]
    hz = 1.0 / np.median(np.diff(tg))
    # angular velocity (IMU axes) and specific force on the GT grid (central differences)
    w = np.zeros((len(tg), 3))
    w[1:-1] = rotation_vectors(np.swapaxes(R[:-2], 1, 2) @ R[2:]) * hz / 2
    w[0], w[-1] = w[1], w[-2]
    acc_w = np.zeros((len(tg), 3))
    acc_w[1:-1] = (pos[2:] - 2 * pos[1:-1] + pos[:-2]) * hz * hz
    acc_w[0], acc_w[-1] = acc_w[1], acc_w[-2]
    f_b = np.einsum("nji,nj->ni", R, acc_w - G_W)
    # IMU sample times = the source flight's own grid (10 per frame window)
    ti = e.imu[(e.imu[:, 0] > ft[0] - 0.05 - 1e-9) & (e.imu[:, 0] <= ft[-1] + 1e-6), 0]
    src_rate = p.get("imu_src_hz")
    if src_rate:  # sampled at src_rate (phase-locked to t=0), linearly interpolated onto the 200 Hz grid
        ts = np.arange(np.floor((ti[0] - 0.1) * src_rate), np.ceil((ti[-1] + 0.1) * src_rate) + 1) / src_rate
    else:
        ts = ti
    q = ts - p.get("dt", 0.0)                # IMU stamped t carries the truth at t - dt
    gyr = np.stack([np.interp(q, tg, w[:, a]) for a in range(3)], 1) * p.get("gscale", 1.0)
    acc = np.stack([np.interp(q, tg, f_b[:, a]) for a in range(3)], 1)
    gyr += p.get("gbias", 0.0) + rng.normal(0, p.get("gsig", 0.01), gyr.shape)
    acc += p.get("abias", 0.0) + rng.normal(0, p.get("asig", 0.05), acc.shape)
    lp = p.get("lp")
    if lp:
        fc, mode = lp
        fs = src_rate or 200.0
        b, a = butter2(fc, fs)
        for arr in (gyr, acc):
            for c in range(3):
                y = lfilter(b, a, arr[:, c])
                if mode == "zero":  # forward-backward: zero phase
                    y = lfilter(b, a, y[::-1])[::-1]
                arr[:, c] = y
    if src_rate:
        gyr = np.stack([np.interp(ti, ts, gyr[:, a]) for a in range(3)], 1)
        acc = np.stack([np.interp(ti, ts, acc[:, a]) for a in range(3)], 1)
    imu = np.concatenate([ti[:, None], acc, gyr], 1)
    gsel = (tg >= ft[0] - 0.2) & (tg <= ft[-1] + 0.2)
    gtn = np.concatenate([tg[gsel, None], matrices_to_poses(T_wi[gsel])], 1)
    # camera angular velocity (camera axes) at the frame times, for the rolling-shutter warp
    Rc = T_wc[:, :3, :3]
    wc = np.zeros((len(tg), 3))
    wc[1:-1] = rotation_vectors(np.swapaxes(Rc[:-2], 1, 2) @ Rc[2:]) * hz / 2
    wcf = np.stack([np.interp(ft, tg, wc[:, a]) for a in range(3)], 1)
    imu[:, 0] += t_shift
    gtn[:, 0] += t_shift
    pr = p.get("purerot")
    if pr:  # frame j re-rendered from anchor frame a = pr*floor(j/pr) by the pure camera rotation a -> j (no parallax)
        Rcf = poses_to_matrices(interpolate_poses(tg, gt[:, 1:8], ft))[:, :3, :3] @ e.T_body_camera[:3, :3]
        items = []
        for j in range(nfr):
            a = pr * (j // pr)
            items.append((e, a, wcf[j], Rcf[a].T @ Rcf[j]))
        return ft + t_shift, imu, gtn, items
    return ft + t_shift, imu, gtn, [(e, j, wcf[j], None) for j in range(nfr)]


def make_maps(e, k1, rho, wc, Ranc=None):
    """output 320x240 pixel -> source 640x480 pixel (float maps)."""
    cam = e.config["camera"]
    fxs, fys, cxs, cys = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    xd, yd = (u - REAL["cx"]) / REAL["fx"], (v - REAL["cy"]) / REAL["fy"]
    xu, yu = xd.copy(), yd.copy()
    for _ in range(8):  # invert x_d = x_u (1 + k1 r_u^2)
        r2 = xu * xu + yu * yu
        xu, yu = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
    d = np.stack([xu, yu, np.ones_like(xu)], -1).reshape(-1, 3)
    if rho:
        dtr = (rho * (v / H - 0.5)).reshape(-1)
        Rr = exp_batch(wc[None, :] * dtr[:, None])     # camera(t + dt_row) -> camera(t)
        d = np.einsum("nij,nj->ni", Rr, d)
    if Ranc is not None:   # camera(j) direction -> anchor camera axes
        d = d @ Ranc.T
    xs, ys = d[:, 0] / d[:, 2], d[:, 1] / d[:, 2]
    mx = (fxs * xs + cxs).reshape(H, W).astype(np.float32)
    my = (fys * ys + cys).reshape(H, W).astype(np.float32)
    return mx, my


def render(item, p):
    e, j, wc, Ranc = item
    src = e.frames[j]
    mx, my = make_maps(e, p.get("k1", 0.0), p.get("rho", 0.0), wc, Ranc)
    img = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if p.get("blur", 0.8):
        img = cv2.GaussianBlur(img, (0, 0), p.get("blur", 0.8))
    if p.get("up2"):
        img = cv2.resize(cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
    if p.get("jpeg"):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(p["jpeg"])])
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return np.repeat(np.repeat(img, 2, 0), 2, 1)


def build(name, parts, p, out, seed):
    rng = np.random.default_rng(seed)
    times, imu, gt, items = [], [], [], []
    t_end = None
    for e, n in parts:
        shift = 0.0 if t_end is None else (t_end + 0.05) - e.frame_times[0]
        ft, im, g, it = segment(e, n, p, rng, shift)
        if t_end is not None:
            im = im[im[:, 0] > imu[-1][-1, 0] + 1e-9]
            g = g[g[:, 0] > gt[-1][-1, 0] + 1e-9]
        times.append(ft); imu.append(im); gt.append(g); items += it
        t_end = ft[-1]
    for d in p.get("dup_at", ()):
        items[d] = items[d - 1]
    base = parts[0][0]
    frames = FrameSequence(lambda i: render(items[i], p), len(items), (2 * H, 2 * W, 3), np.uint8, None)
    T_ci_cfg = T_cam_imu_real()
    if p.get("phi_cfg"):   # config extrinsic error: config R_cam_imu = Exp(phi) R_true (camera axes); the IMU stays true
        T_ci_cfg[:3, :3] = rodrigues(p["phi_cfg"]) @ T_ci_cfg[:3, :3]
    T_ic = np.linalg.inv(T_ci_cfg)
    config = {**base.config, "episode": {**base.config["episode"], "num_frames": len(items)},
              "camera": {**base.config["camera"], "fx": REAL["fx"] * 2, "fy": REAL["fy"] * 2,
                         "cx": (REAL["cx"] + 0.5) * 2 - 0.5, "cy": (REAL["cy"] + 0.5) * 2 - 0.5},
              "imu": {**base.config["imu"], "T_imu_cam": T_ic.reshape(-1).tolist(),
                      "T_cam_imu": T_ci_cfg.reshape(-1).tolist()}}
    ep = dataclasses.replace(base, name=name, config=config, frame_times=np.concatenate(times), frames=frames,
                             imu=np.concatenate(imu), ground_truth=np.concatenate(gt), T_body_camera=T_ic,
                             meta={k: v for k, v in base.meta.items() if k not in ("hash", "path")})
    ep.check_consistency()
    path = os.path.join(out, name + ".zip")
    write_episode(ep, path)
    return path


def plan():
    """name -> (source flight indices, frame counts, effects). Factorial-style: each episode mixes effects, so each
    measurement is calibrated over several values and flights."""
    D = [-0.015, 0.0, 0.008, 0.025]
    RHO = [0.0, 0.015, 0.030]
    K1 = [0.0, -0.05, 0.05]
    eps = {}
    rng = np.random.default_rng(9)
    lens = [531, 1170, 2400, 802, 579, 968, 1314, 683, 531, 1170, 2400, 783, 590, 1397, 531, 1200, 2332, 682, 1200, 600]
    imu_modes = [{}, {"lp": (30.0, "zero")}, {"imu_src_hz": 100.0}, {"imu_src_hz": 62.5}, {"lp": (20.0, "causal")}]
    img_modes = [{}, {"jpeg": 50}, {"jpeg": 80}, {"up2": True}, {"up2": True, "jpeg": 70}]
    for i, N in enumerate(lens):
        p = {"dt": D[i % 4], "rho": RHO[(i // 4 + i) % 3], "k1": K1[(i // 2 + i) % 3], "gscale": [1.0, 1.02][(i // 3) % 2],
             **imu_modes[i % 5], **img_modes[(i // 5 + i) % 5],
             "gbias": list(np.round(rng.uniform(-0.01, 0.01, 3), 4)), "abias": list(np.round(rng.uniform(-0.05, 0.05, 3), 3)),
             "gsig": float(np.round(rng.uniform(0.005, 0.015), 4)), "asig": float(np.round(rng.uniform(0.03, 0.08), 3))}
        if i % 3 == 1:
            nd = 1 + i % 7
            p["dup_at"] = sorted(set(int(v) for v in rng.integers(30, N - 1, nd)))
        if i == 6:
            p["dup_at"] = [100, 101, 102, 103, 500, 777]   # a burst of 4, gaps
        src = [(5 * i + 3) % 240, (5 * i + 120) % 240]
        parts = [(src[0], min(N, 1200))] + ([(src[1], N - 1200)] if N > 1200 else [])
        eps[f"r9_{i:02d}_{N}"] = (parts, p)
    # batch 2: the values batch 1 misses (k1 > 0, |k1| = 0.08, config-extrinsic misalignment, larger lags, scale < 1)
    b2 = [(1170, {"k1": 0.05, "phi_cfg": [0.010, -0.006, 0.012], "lp": (30.0, "zero")}),
          (531, {"k1": 0.05, "dt": 0.040, "imu_src_hz": 100.0, "jpeg": 60}),
          (802, {"k1": 0.08, "rho": 0.020, "phi_cfg": [-0.012, 0.008, 0.0], "lp": (30.0, "zero")}),
          (2400, {"k1": 0.05, "dt": -0.030, "gscale": 0.99, "jpeg": 75}),
          (683, {"phi_cfg": [0.0, 0.015, -0.010], "dt": 0.012, "rho": 0.010, "up2": True}),
          (968, {"k1": -0.08, "dt": 0.050, "gscale": 1.03, "lp": (30.0, "zero")})]
    for i, (N, q) in enumerate(b2):
        i2 = 20 + i
        p = {"dt": 0.0, "rho": 0.0, "k1": 0.0, "gscale": 1.0, **q,
             "gbias": list(np.round(rng.uniform(-0.01, 0.01, 3), 4)), "abias": list(np.round(rng.uniform(-0.05, 0.05, 3), 3)),
             "gsig": float(np.round(rng.uniform(0.005, 0.015), 4)), "asig": float(np.round(rng.uniform(0.03, 0.08), 3))}
        src = [(7 * i2 + 11) % 240, (7 * i2 + 130) % 240]
        parts = [(src[0], min(N, 1200))] + ([(src[1], N - 1200)] if N > 1200 else [])
        eps[f"r9_{i2:02d}_{N}"] = (parts, p)
    # batch 3: pure rotation (no parallax): isolates the estimator from translational flow
    b3 = [(600, {}), (600, {"dt": 0.025, "rho": 0.030, "k1": -0.05, "gscale": 1.02, "lp": (30.0, "zero")}),
          (600, {"dt": -0.015, "rho": 0.015, "k1": 0.05, "imu_src_hz": 100.0, "jpeg": 70}),
          (600, {"dt": 0.008, "phi_cfg": [0.010, -0.006, 0.012], "gscale": 0.99, "up2": True})]
    for i, (N, q) in enumerate(b3):
        i3 = 30 + i
        p = {"dt": 0.0, "rho": 0.0, "k1": 0.0, "gscale": 1.0, "purerot": 40, **q,
             "gbias": list(np.round(rng.uniform(-0.01, 0.01, 3), 4)), "abias": list(np.round(rng.uniform(-0.05, 0.05, 3), 3)),
             "gsig": float(np.round(rng.uniform(0.005, 0.015), 4)), "asig": float(np.round(rng.uniform(0.03, 0.08), 3))}
        eps[f"r9_{i3:02d}_pr{N}"] = ([((11 * i3 + 7) % 240, N)], p)
    return eps


def check_imu(e):
    """Convention check: IMU synthesized on the SOURCE rig (T_body_camera of the flight) vs the simulator's IMU."""
    global T_cam_imu_real
    keep = T_cam_imu_real
    T_cam_imu_real = lambda: np.linalg.inv(e.T_body_camera)
    ft, im, g, _ = segment(e, 1200, {"gsig": 0, "asig": 0}, np.random.default_rng(0), 0.0)
    T_cam_imu_real = keep
    o = e.imu[(e.imu[:, 0] > ft[0] - 0.05 - 1e-9) & (e.imu[:, 0] <= ft[-1] + 1e-6)]
    for a, nm in ((slice(4, 7), "gyro"), (slice(1, 4), "accel")):
        d = o[:, a] - im[:, a]
        print(nm, "corr", [round(float(np.corrcoef(o[:, a][:, c], im[:, a][:, c])[0, 1]), 4) for c in range(3)],
              "mean diff", np.round(d.mean(0), 4), "std diff", np.round(d.std(0), 4), "std synth", np.round(im[:, a].std(0), 3))


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if "--check" in sys.argv:
        check_imu(read_episode(SRC[3]))
        sys.exit()
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
    eps = plan()
    truth = {}
    tp = os.path.join(out, "truth.json")
    if os.path.exists(tp):
        truth = json.load(open(tp))
    for name, (parts, p) in eps.items():
        if only and name not in only:
            continue
        E = [(read_episode(SRC[s]), n) for s, n in parts]
        path = build(name, E, p, out, seed=hash(name) % (1 << 31) if False else int(name[3:5]) + 1000)
        truth[name] = {"N": sum(n for _, n in parts), "src": [os.path.basename(SRC[s]) for s, _ in parts], **p}
        json.dump(truth, open(tp, "w"), indent=1, default=float)
        print(name, path, {k: v for k, v in p.items() if k not in ("gbias", "abias")}, flush=True)
