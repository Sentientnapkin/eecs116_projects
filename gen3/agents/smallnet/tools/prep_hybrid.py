"""Build lv4/lv5-compatible .npz caches for SentientNapkin/viobench-hybrid-large.

Extracts from /data/backups/rganapa/Sebastian/hybrid_large/{train,val}/*.tar into
/data/backups/rganapa/Sebastian/tmp/smallnet_hybrid/cache/{train,val}/.
- For synth episodes already cached in gen3/agents/net/cache/{train,val}/, creates symlinks.
- For real episodes (and any missing synth episodes), decodes 320x240 mp4, applies dup_indices,
  computes 128x96 area-resampled gray matching prep2.py, rotates physical IMU & GT body velocity
  by r10_Rv = Rd^T @ R_cam_imu (matching r10.c R10_VIMU=1 virtual stage-3 mount), and saves
  phases (0, 2) for train and (0,) for val.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "/data/backups/rganapa/Sebastian/eecs116_projects")
from viobench.tools.geometry import interpolate_poses, poses_to_matrices

HYBRID_ROOT = Path("/data/backups/rganapa/Sebastian/hybrid_large")
NET_CACHE = Path("/data/backups/rganapa/Sebastian/gen3/agents/net/cache")
OUT_CACHE = Path("/data/backups/rganapa/Sebastian/tmp/smallnet_hybrid/cache")

# Stage-3 default R_cam_imu (Rd) and T_bc = Rd^T (with 0 translation for net training)
RD = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
T_BC_VIRT = np.eye(4, dtype=np.float64)
T_BC_VIRT[:3, :3] = RD.T


def area_matrix(n_out: int, n_in: int) -> np.ndarray:
    s = n_in / n_out
    W = np.zeros((n_out, n_in), np.float32)
    for i in range(n_out):
        lo, hi = i * s, (i + 1) * s
        for j in range(int(np.floor(lo)), min(n_in, int(np.ceil(hi)))):
            W[i, j] = (min(hi, j + 1) - max(lo, j)) / s
    return W


WX = area_matrix(128, 320)
WY = area_matrix(96, 240)


def exp_rot(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w, axis=1)
    k = np.where(th > 1e-9, 1.0 / np.maximum(th, 1e-12), 0.0)
    a = w * k[:, None]
    c, s = np.cos(th), np.sin(th)
    out = np.zeros((len(w), 3, 3), dtype=np.float64)
    for i in range(len(w)):
        if th[i] > 1e-9:
            x = a[i]
            Kx = np.array([[0.0, -x[2], x[1]], [x[2], 0.0, -x[0]], [-x[1], x[0], 0.0]])
            out[i] = np.eye(3) + s[i] * Kx + (1.0 - c[i]) * (Kx @ Kx)
        else:
            wx, wy, wz = w[i]
            out[i] = np.eye(3) + np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]])
    return out


def gray128_from_320(arr320: np.ndarray, idx: int) -> np.ndarray:
    g = arr320[idx].astype(np.float32)
    o = WY @ g @ WX.T
    return np.clip(np.floor(o + 0.5), 0, 255).astype(np.uint8)


def process_shard(args: tuple[str, list[dict], tuple[int, ...], str]) -> list[tuple[str, str]]:
    shard_rel, rows, phases, split = args
    shard_path = HYBRID_ROOT / shard_rel
    out_dir = OUT_CACHE / split
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    todo = []
    for r in rows:
        out_p = out_dir / f"{r['episode_id']}.npz"
        if out_p.exists() or out_p.is_symlink():
            results.append((r["episode_id"], "cached"))
        else:
            todo.append(r)
    if not todo:
        return results

    with tarfile.open(shard_path, "r") as tf:
        for r in todo:
            eid = r["episode_id"]
            out_p = out_dir / f"{eid}.npz"
            mp4_b = tf.extractfile(f"{eid}.mp4").read()
            npz_b = tf.extractfile(f"{eid}.npz").read()
            d = np.load(io.BytesIO(npz_b), allow_pickle=False)

            with tempfile.NamedTemporaryFile(suffix=".mp4", dir="/data/backups/rganapa/Sebastian/tmp/smallnet_hybrid") as ftmp:
                ftmp.write(mp4_b)
                ftmp.flush()
                cap = cv2.VideoCapture(ftmp.name)
                frs = []
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    # MP4 is encoded from 320x240 gray; mean across BGR matches RGB->gray mean
                    frs.append(bgr.mean(axis=2))
                cap.release()
            arr320 = np.stack(frs, axis=0).astype(np.float32)
            if "dup_indices" in d:
                for idx in d["dup_indices"]:
                    ii = int(idx)
                    if 0 < ii < len(arr320):
                        arr320[ii] = arr320[ii - 1]

            t = d["frame_times"].astype(np.float64)
            N = len(t)
            assert len(arr320) == N, (eid, len(arr320), N)

            gt = d["ground_truth"].astype(np.float64)
            h = 0.005
            tt = np.stack([np.maximum(t - h, gt[0, 0]), t, np.minimum(t + h, gt[-1, 0])])
            Tb = np.stack([poses_to_matrices(interpolate_poses(gt[:, 0], gt[:, 1:8], x)) for x in tt])
            dt_gt = np.maximum(tt[2] - tt[0], 1e-6)[:, None]
            vw = (Tb[2, :, :3, 3] - Tb[0, :, :3, 3]) / dt_gt
            vb_phys = np.einsum("nji,nj->ni", Tb[1, :, :3, :3], vw)

            # Virtual stage-3 mount rotation matching r10.c R10_VIMU=1:
            # Rv = Rd^T @ R_cam_imu (identity for synth episodes)
            R_ci = d["T_cam_imu"][:3, :3].astype(np.float64)
            Rv = RD.T @ R_ci
            vb_all = vb_phys @ Rv.T

            imu = d["imu"].astype(np.float64)
            ti = imu[:, 0]
            a_v = imu[:, 1:4] @ Rv.T
            w_v = imu[:, 4:7] @ Rv.T
            dt_i = np.diff(ti, prepend=ti[0] - 0.005)
            dR = exp_rot(w_v * dt_i[:, None])
            Rc = np.empty_like(dR)
            cur = np.eye(3, dtype=np.float64)
            for i in range(len(dR)):
                cur = cur @ dR[i]
                Rc[i] = cur
            Vc = np.cumsum(np.einsum("nij,nj->ni", Rc, a_v) * dt_i[:, None], axis=0)

            intr = d["intrinsics"].astype(np.float64)
            s = 128.0 / 320.0
            K = np.array([intr[0] * s, intr[1] * s, (intr[2] + 0.5) * s - 0.5, (intr[3] + 0.5) * s - 0.5], dtype=np.float64)

            out_dict = {}
            for p in phases:
                anchors = np.arange(p, N, 5)
                if len(anchors) < 2:
                    continue
                fr128 = np.stack([gray128_from_320(arr320, int(j)) for j in anchors])
                idx_end = np.clip(np.searchsorted(ti, t[anchors] + 1e-6, side="right") - 1, 0, len(ti) - 1)
                fm = np.zeros((len(anchors), 3), dtype=np.float32)
                gm = np.zeros((len(anchors), 3), dtype=np.float32)
                for a_i, j in enumerate(anchors):
                    t_lo = t[j - 1] if j > 0 else t[0] - 0.05
                    lo = int(np.searchsorted(ti, t_lo + 1e-6, side="right"))
                    hi = int(idx_end[a_i]) + 1
                    if lo >= hi:
                        lo = max(0, hi - 1)
                    fm[a_i] = a_v[lo:hi].mean(axis=0)
                    gm[a_i] = w_v[lo:hi].mean(axis=0)
                out_dict.update({
                    f"frames{p}": fr128,
                    f"Rcum{p}": Rc[idx_end].astype(np.float32),
                    f"Vint{p}": Vc[idx_end].astype(np.float32),
                    f"fmean{p}": fm,
                    f"gmean{p}": gm,
                    f"vb{p}": vb_all[anchors].astype(np.float32),
                })

            tmp_npz = out_p.with_suffix(".tmp.npz")
            np.savez(
                tmp_npz,
                K=K,
                Tbc=T_BC_VIRT,
                fx320=np.float64(intr[0]),
                **out_dict,
            )
            os.replace(tmp_npz, out_p)
            results.append((eid, "ok"))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    Path("/data/backups/rganapa/Sebastian/tmp/smallnet_hybrid").mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(HYBRID_ROOT / "manifest.parquet")

    for split in ("train", "val"):
        (OUT_CACHE / split).mkdir(parents=True, exist_ok=True)

    # Symlink synth episodes already present in NET_CACHE
    linked = 0
    for split in ("train", "val"):
        sub = df[(df["split"] == split) & (df["domain"] == "synth")]
        for eid in sub["episode_id"]:
            src = NET_CACHE / split / f"{eid}.npz"
            dst = OUT_CACHE / split / f"{eid}.npz"
            if src.exists() and not dst.exists() and not dst.is_symlink():
                dst.symlink_to(src)
                linked += 1
    print(f"Symlinked {linked} existing synth npzs from {NET_CACHE}", flush=True)

    # Also symlink full val749 from NET_CACHE/val into OUT_CACHE/val749
    v749_dir = OUT_CACHE / "val749"
    v749_dir.mkdir(parents=True, exist_ok=True)
    for src in (NET_CACHE / "val").glob("*.npz"):
        dst = v749_dir / src.name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)

    # Process remaining episodes by shard
    jobs = []
    for (split, shard), grp in df.groupby(["split", "shard"]):
        phases = (0, 2) if split == "train" else (0,)
        rows = grp.to_dict("records")
        jobs.append((shard, rows, phases, split))

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_shard, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += len(res)
            n_ok = sum(1 for _, st in res if st == "ok")
            print(f"[{time.time()-t0:5.1f}s] {done}/{len(df)} processed (new={n_ok})", flush=True)

    # Write manifest jsonl for hybrid cache
    meta_out = OUT_CACHE / "manifest.json"
    df.to_json(meta_out, orient="records", lines=True)
    print("DONE building hybrid cache at", OUT_CACHE, flush=True)


if __name__ == "__main__":
    main()
