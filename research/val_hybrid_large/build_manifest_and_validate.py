"""Build manifest.parquet and run integrity + zero-leakage + VIOBench round-trip validation."""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

OUT_ROOT = common.SEB_ROOT / "hybrid_large"
META_DIR = common.SEB_ROOT / "hybrid_large_meta"
COLS = ["episode_id", "split", "domain", "source", "scene_id", "duration_s", "frames", "is_degraded", "fov_deg", "shard"]


def load_all_rows() -> pd.DataFrame:
    rows = []
    for p in sorted(META_DIR.glob("*.jsonl")):
        with open(p) as f:
            for ln in f:
                if ln.strip():
                    rows.append(json.loads(ln))
    df = pd.DataFrame(rows)[COLS]
    df["is_degraded"] = df["is_degraded"].astype(bool)
    df["frames"] = df["frames"].astype(int)
    df["duration_s"] = df["duration_s"].astype(float)
    df["fov_deg"] = df["fov_deg"].astype(float)
    return df


def verify_shards_and_leakage(df: pd.DataFrame) -> None:
    assert df["episode_id"].is_unique, "Duplicate episode_ids found!"
    tr_scenes = set(df[df["split"] == "train"]["scene_id"])
    va_scenes = set(df[df["split"] == "val"]["scene_id"])
    overlap = tr_scenes & va_scenes
    assert not overlap, f"LEAKAGE detected! Shared scene_ids: {overlap}"

    # Verify every shard archive has matching mp4/npz pairs and validate 1 sample per (split, source)
    shard_to_eps = df.groupby("shard")["episode_id"].apply(set).to_dict()
    total_bytes = 0
    for sh, expected_eps in sorted(shard_to_eps.items()):
        sp = OUT_ROOT / sh
        assert sp.exists(), f"Missing shard: {sp}"
        total_bytes += sp.stat().st_size
        with tarfile.open(sp, "r") as tf:
            names = set(tf.getnames())
            for eid in expected_eps:
                assert f"{eid}.mp4" in names and f"{eid}.npz" in names, f"Missing member for {eid} in {sh}"

    print(f"Verified {len(shard_to_eps)} shards, {len(df)} episodes, total size = {total_bytes / 1e9:.2f} GB, ZERO scene overlap.")

    rng = np.random.default_rng(7)
    for (split, source), grp in df.groupby(["split", "source"]):
        sample_row = grp.iloc[int(rng.integers(0, len(grp)))]
        sh_path = OUT_ROOT / sample_row["shard"]
        eid = sample_row["episode_id"]
        with tarfile.open(sh_path, "r") as tf:
            mp4_b = tf.extractfile(f"{eid}.mp4").read()
            npz_b = tf.extractfile(f"{eid}.npz").read()
        npz = np.load(io.BytesIO(npz_b), allow_pickle=False)
        for k in ("frame_times", "imu", "ground_truth", "T_body_camera", "T_cam_imu", "intrinsics", "dup_indices", "config_json"):
            assert k in npz, f"{eid} missing {k}"
        ft = npz["frame_times"]
        imu = npz["imu"]
        gt = npz["ground_truth"]
        assert len(ft) == sample_row["frames"], f"{eid} frame_times mismatch"
        assert np.all(np.diff(ft) > 0), f"{eid} non-monotonic frame_times"
        assert imu.ndim == 2 and imu.shape[1] == 7 and np.all(np.isfinite(imu)), f"{eid} bad imu"
        assert gt.ndim == 2 and gt.shape[1] == 8 and np.all(np.isfinite(gt)), f"{eid} bad gt"
        qn = np.linalg.norm(gt[:, 4:8], axis=1)
        assert np.allclose(qn, 1.0, atol=1e-3), f"{eid} non-unit gt quat"

        idx_g = np.clip(np.searchsorted(gt[:, 0], imu[:200, 0]) - 1, 0, len(gt) - 1)
        g_mean = (common.q_xyzw_to_R(gt[idx_g, 4:8]) @ imu[:200, 1:4, None])[..., 0].mean(0)
        assert g_mean[2] > 5.0, f"{eid} gravity check failed: {g_mean}"

        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(common.SEB_TMP)) as tf_mp4:
            tf_mp4.write(mp4_b)
            tf_mp4.flush()
            cap = cv2.VideoCapture(tf_mp4.name)
            cnt = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if cnt == 0:
                    assert fr.shape[:2] == (240, 320), f"{eid} bad frame shape {fr.shape}"
                cnt += 1
            cap.release()
            assert cnt == len(ft), f"{eid} mp4 decoded {cnt} != {len(ft)}"
        print(f"  OK [{split}/{source}] {eid}: frames={cnt}, dur={sample_row['duration_s']:.1f}s, g_z={g_mean[2]:.2f}, deg={sample_row['is_degraded']}")


def write_outputs(df: pd.DataFrame) -> None:
    man_path = OUT_ROOT / "manifest.parquet"
    df.to_parquet(man_path, index=False)

    summary_tbl = df.groupby(["split", "domain", "source"]).agg(
        episodes=("episode_id", "count"),
        degraded=("is_degraded", "sum"),
        scenes=("scene_id", "nunique"),
        hours=("duration_s", lambda s: s.sum() / 3600.0),
    )
    shard_files = sorted(OUT_ROOT.glob("*/*.tar"))
    total_gb = sum(p.stat().st_size for p in shard_files) / 1e9
    readme = f"""---
license: other
tags:
- visual-inertial-odometry
- viobench
- robotics
pretty_name: VIOBench Hybrid Large (Real + Synthetic)
---

# `viobench-hybrid-large`

Standardized 320x240 grayscale CRF-10 MP4 + `.npz` WebDataset shards matching the calibrated `r8/r9` VIOBench rig across real-world and synthetic flights with zero scene/flight leakage between `train` and `val`.

- **Total episodes:** {len(df)} (`train`: {(df['split']=='train').sum()}, `val`: {(df['split']=='val').sum()})
- **Real / Synthetic:** `real`: {(df['domain']=='real').sum()}, `synth`: {(df['domain']=='synth').sum()}
- **Shards:** {len(shard_files)} `.tar` files ({total_gb:.2f} GB total)
- **Total flight duration:** {df['duration_s'].sum() / 3600.0:.2f} hours

## Split Summary

```
{summary_tbl.to_string()}
```
"""
    (OUT_ROOT / "README.md").write_text(readme)
    print(f"Wrote {man_path} and README.md")
    print(summary_tbl)


def run_wasm_roundtrip(df: pd.DataFrame, wasm_path: Path) -> None:
    """Unpack 1 sample per source into native VIOBench .zip and run `viobench evaluate`."""
    import subprocess
    import viobench.tools.datasets as vd
    from viobench.tools.abi.config import make_config

    out_dir = common.SEB_TMP / "hl_wasm_val"
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        for src, grp in df.groupby("source"):
            # Pick a clean val episode if available, else train
            sub = grp[(grp["split"] == "val") & (~grp["is_degraded"])]
            if len(sub) == 0:
                sub = grp[~grp["is_degraded"]]
            if len(sub) == 0:
                sub = grp
            row = sub.iloc[0]
            eid = row["episode_id"]
            with tarfile.open(OUT_ROOT / row["shard"], "r") as tf:
                mp4_b = tf.extractfile(f"{eid}.mp4").read()
                npz = np.load(io.BytesIO(tf.extractfile(f"{eid}.npz").read()), allow_pickle=False)
            with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(common.SEB_TMP)) as tf_mp4:
                tf_mp4.write(mp4_b)
                tf_mp4.flush()
                cap = cv2.VideoCapture(tf_mp4.name)
                frs = []
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    frs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
                cap.release()
            frames = np.stack(frs, axis=0)
            cfg_flat = json.loads(str(npz["config_json"]))
            intr = npz["intrinsics"]
            T_bc = npz["T_body_camera"]
            cfg = make_config(
                width=int(cfg_flat["width"]),
                height=int(cfg_flat["height"]),
                channels=1,
                frame_rate_hz=float(cfg_flat.get("frame_rate_hz", 20.0)),
                num_frames=int(len(frames)),
                hover_seconds=0.0,
                T_body_camera=T_bc.tolist(),
                imu=cfg_flat.get("imu", common.DEFAULT_REAL_IMU_NOISE),
                intrinsics={
                    "fx": float(intr[0]),
                    "fy": float(intr[1]),
                    "cx": float(intr[2]),
                    "cy": float(intr[3]),
                },
                episode_name=eid,
            )
            ep = vd.Episode(
                name=eid,
                config=cfg,
                frame_times=npz["frame_times"],
                frames=frames,
                imu=npz["imu"],
                ground_truth=npz["ground_truth"],
                T_body_camera=T_bc,
            )
            zp = out_dir / f"{eid}.zip"
            vd.write_episode(ep, zp)
            viobench_bin = "/data/backups/rganapa/Sebastian/venv-teacher/bin/viobench"
            res = subprocess.run(
                [viobench_bin, "evaluate", str(wasm_path), str(zp)],
                capture_output=True, text=True, timeout=180,
            )
            print(f"WASM EVAL [{src}] {eid} rc={res.returncode}:")
            for ln in res.stdout.strip().splitlines()[-4:]:
                print("  ", ln)
            assert res.returncode == 0, f"viobench evaluate failed on {eid}: {res.stderr}"
    finally:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-wasm", type=Path, default=None)
    args = ap.parse_args()

    df = load_all_rows()
    verify_shards_and_leakage(df)
    write_outputs(df)
    if args.eval_wasm is not None:
        run_wasm_roundtrip(df, args.eval_wasm)
