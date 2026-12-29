#!/usr/bin/env python3
"""Writes what each version is told, for whole flights, to <work>/speeds and <work>/depth.

    python3 prepare.py speeds <work> <vio_research> <A2_kd .pt>     tables "t_ns,vx,vy,vz,sx,sy,sz": IMU velocity in IMU axes at every image
    python3 prepare.py depth  <work> <vio_research> <MiDaS folder>  inverse depth of the images in the first 3 s of every start (V2_03: 10 s, it starts late)
"""
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

KIND, WORK, REPO, MODEL = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path[:0] = [str(REPO / "velnet"), str(REPO / "bench")]
import bench  # noqa: E402
import data  # noqa: E402
from model import VelocityNet, make_input  # noqa: E402

SIZE = (376, 240)
FLIGHTS = [f for f in bench.CONFIG["flights"] if (bench.DATA / f).is_dir()]


def load(flight):
    folder = bench.DATA / flight
    cam = yaml.safe_load((folder / "cam0/sensor.yaml").read_text())
    names = [line.strip().split(",") for line in (folder / "cam0/data.csv").open() if line[0].isdigit()]
    imu = np.loadtxt(folder / "imu0/data.csv", delimiter=",", comments="#", dtype=np.float64)
    first = int(next(line for line in (folder / "imu0/data.csv").open() if line[0].isdigit()).split(",")[0])
    ns = np.array([int(n) for n, _ in names])
    stamps = np.loadtxt(folder / "imu0/data.csv", delimiter=",", comments="#", usecols=0, converters=int, dtype=np.int64)
    imu[:, 0] = (stamps - first) * 1e-9
    return folder, cam, ns, (ns - first) * 1e-9, [f for _, f in names], imu, first


def small(folder, name):
    return cv2.resize(cv2.imread(str(folder / "cam0/data" / name), 0), SIZE, interpolation=cv2.INTER_AREA)


def true_velocity(flight, ns):
    """In IMU axes, from the benchmark's ground truth (its own velocity column); nan outside of it."""
    x = np.loadtxt(bench.GROUND_TRUTH / f"{flight}.csv", delimiter=",", comments="#")
    raw = bench.load_truth(flight)
    truth = np.column_stack([(raw[:, 0] - raw[0, 0]) * 1e-9, raw[:, 1:4], raw[:, 5:8], raw[:, 4]])
    t = (ns - raw[0, 0]) * 1e-9
    p, R = bench.interpolate(t, truth)
    v = np.stack([np.interp(t, truth[:, 0], x[:, k]) for k in (8, 9, 10)], 1)
    slope = (bench.interpolate(t + .025, truth)[0] - bench.interpolate(t - .025, truth)[0]) / .05
    inside = (t > truth[0, 0] + .05) & (t < truth[-1, 0] - .05)
    print(f"  {flight}: truth columns against slope of the position, median {np.median(np.linalg.norm(v - slope, axis=1)[inside]):.3f} m/s")
    v = np.einsum("nji,nj->ni", R, v)
    v[~inside] = np.nan
    return v


def save(kind, flight, ns, v, s):
    out = WORK / "speeds" / kind / f"{flight}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for n, a, b in zip(ns, v, np.broadcast_to(s, v.shape)):
            if np.isfinite(a).all():
                f.write(f"{n}," + ",".join(f"{x:.5f}" for x in (*a, *b)) + "\n")


def speeds():
    net = VelocityNet()
    saved = torch.load(MODEL)
    data.refuse_euroc(saved["trained_on"], "training")
    net.load_state_dict(saved["model"])
    net.eval()
    for number, flight in enumerate(FLIGHTS):
        folder, cam, ns, t, names, imu, first = load(flight)
        # the network's camera is that of viobench.cpp: 320x240 without distortion, with the focal length of 376x240
        scale = SIZE[0] / 752
        fx, fy, cx, cy = cam["intrinsics"]
        K = np.array([[fx * scale, 0, (cx + .5) * scale - .5], [0, fy * scale, (cy + .5) * scale - .5], [0, 0, 1]])
        to = np.array([[K[0, 0], 0, 159.5], [0, K[1, 1], 119.5], [0, 0, 1]])
        maps = cv2.initUndistortRectifyMap(K, np.array(cam["distortion_coefficients"]), None, to, (320, 240), cv2.CV_16SC2)
        pictures = np.stack([data.small_gray(cv2.remap(small(folder, n), *maps, cv2.INTER_LINEAR)) for n in names])
        R_body_imu = data.R_BODY_CAM @ np.array(cam["T_BS"]["data"]).reshape(4, 4)[:3, :3].T
        gyro, accel = imu[:, 1:4] @ R_body_imu.T, imu[:, 4:7] @ R_body_imu.T
        truth = true_velocity(flight, ns)
        x = data.anchors(t, np.arange(len(t)), pictures, imu[:, 0], accel, gyro, np.zeros((len(t), 3)))
        # partner: the image 0.25 s earlier
        partner = np.clip(np.searchsorted(t, t - data.GAP - .025), 0, len(t) - 1)
        good = np.flatnonzero(np.abs(t - t[partner] - data.GAP) < .03)
        order = np.stack([partner[good], good], 1).ravel()  # make_input wants pairs side by side
        d = types.SimpleNamespace(**{k: torch.from_numpy(x[k][order]) for k in ("frames", "Rcum", "Vint", "fmean", "gmean", "vb")})
        n = len(order)
        s = data.W / 320
        d.K = torch.tensor([to[0, 0] * s, to[1, 1] * s, 160 * s - .5, 120 * s - .5]).float().expand(n, 4)
        d.fx, d.gravity, d.imu_noise = torch.full((n,), float(to[0, 0])), torch.zeros(n, 3), torch.zeros(n, 2)
        d.R_body_cam = torch.tensor(data.R_BODY_CAM).float()
        # gravity only matters when a pair is replayed at another speed
        with torch.no_grad():
            image, vec, _ = make_input(d, torch.arange(0, n, 2), tell=False)
            mean, log_var = (o[:, 1].double().numpy() for o in net(image, vec))
        v = np.full((len(t), 3), np.nan)
        sigma = np.full((len(t), 3), np.nan)
        v[good] = mean @ R_body_imu
        sigma[good] = np.sqrt(np.exp(log_var) @ R_body_imu ** 2)
        moving = np.linalg.norm(truth, axis=1) > .5
        e = (v - truth)[moving & np.isfinite(v).all(1) & np.isfinite(truth).all(1)]
        z = e / sigma[moving & np.isfinite(v).all(1) & np.isfinite(truth).all(1)]
        print(f"  CNN: rms error per axis {np.sqrt((e ** 2).mean()):.3f} m/s, median length {np.median(np.linalg.norm(e, axis=1)):.3f}, "
              f"rms of error/sigma {np.sqrt((z ** 2).mean()):.2f}; answering zero: rms per axis {np.sqrt(np.nanmean(truth[moving] ** 2)):.3f}", flush=True)
        save("cnn", flight, ns, v, sigma)
        save("zero", flight, ns, np.zeros_like(v), 1.0)
        save("noisy", flight, ns, truth + np.random.default_rng(number).normal(0, .3, v.shape), .3)
        for size in (.1, .2):
            save(f"noisy{size}", flight, ns, truth + np.random.default_rng([number, int(size * 10)]).normal(0, size, v.shape), size)
        save("exact", flight, ns, truth, .02)


def depth():
    if not hasattr(torch.jit, "script"):  # gone from new PyTorch; geffnet only uses it to save memory in training
        torch.jit.script = lambda f=None, *args, **kw: f
    import geffnet
    names = ["beit", "swin_common", "swin2", "swin", "levit", "vit", "next_vit"]
    sys.path.insert(0, str(MODEL.parent))

    class Anything(types.ModuleType):  # the big encoders of MiDaS 3 are not used
        def __getattr__(self, name):
            return None
    package = types.ModuleType("midas")
    package.__path__ = [str(MODEL)]
    sys.modules["midas"] = package
    for name in ["", *("." + n for n in names)]:
        sys.modules["midas.backbones" + name] = Anything("midas.backbones" + name)
        sys.modules["midas.backbones" + name].__path__ = []
    torch.hub.load = lambda repo, name, **kw: getattr(geffnet, name)(pretrained=False, exportable=kw.get("exportable", False))
    from midas.midas_net_custom import MidasNet_small
    net = MidasNet_small(None, features=64, backbone="efficientnet_lite3", exportable=True, non_negative=True, blocks={"expand": True})
    net.load_state_dict(torch.load(MODEL.parent / "ext/midas_small.pt", map_location="cpu"))
    net.eval()
    torch.set_num_threads(4)
    args = types.SimpleNamespace(moving_starts=10, runs=20)
    for flight in FLIGHTS:
        folder, _, ns, t, names, _, _ = load(flight)
        out = WORK / "depth" / flight
        out.mkdir(parents=True, exist_ok=True)
        starts = bench.moving_starts(flight, args)
        todo = [i for i in range(len(t)) if ((t[i] >= starts - .001) & (t[i] < starts + (10 if flight == 'V2_03_difficult' else 3.1))).any() and not (out / f"{ns[i] // 1000}.png").exists()]
        for k in range(0, len(todo), 16):
            x = np.stack([cv2.resize(small(folder, names[i]), (256, 160), interpolation=cv2.INTER_AREA) for i in todo[k:k + 16]]) / 255.0
            x = (x[:, None] - np.array([.485, .456, .406])[:, None, None]) / np.array([.229, .224, .225])[:, None, None]
            with torch.no_grad():
                y = net(torch.from_numpy(x).float()).numpy()
            for i, z in zip(todo[k:k + 16], y):
                z = (z - z.min()) / max(z.max() - z.min(), 1e-9)
                cv2.imwrite(str(out / f"{ns[i] // 1000}.png"), np.round(z * 65535).astype(np.uint16))
        print(flight, len(todo), "images", flush=True)


speeds() if KIND == "speeds" else depth()
