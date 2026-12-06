"""Ingest synthetic train (500 from viobench-stage3 shards) + held-out val (80 from val749) into hybrid_large."""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import get_token, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import viobench.tools.datasets as vd

SEB_ROOT = common.SEB_ROOT
OUT_ROOT = SEB_ROOT / "hybrid_large"
META_DIR = SEB_ROOT / "hybrid_large_meta"
HF_CACHE = common.SEB_TMP / "hf"
VAL749_DIR = SEB_ROOT / "gen3/pools/val749"
SYNTH38_PATH = Path(__file__).resolve().parents[1] / "val_hybrid_v2/synth38_manifest.json"

SYNTH_T_CAM_IMU = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
SYNTH_T_BODY_CAM = np.linalg.inv(SYNTH_T_CAM_IMU)
SYNTH_IMU_NOISE = {
    "rate_hz": 200.0,
    "accel_noise_std": 0.28,
    "gyro_noise_std": 0.07,
    "accel_bias_init_max": 0.2,
    "gyro_bias_init_max": 0.02,
    "accel_bias_random_walk": 0.001,
    "gyro_bias_random_walk": 0.0006,
    "gravity": [0.0, 0.0, -9.81],
}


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


def _extract_val_scene(zp: Path) -> tuple[str, float, str]:
    with zipfile.ZipFile(zp) as zf:
        ep_j = next(n for n in zf.namelist() if n.endswith("episode.json"))
        d = json.loads(zf.read(ep_j))
    meta = d.get("meta", {})
    sc = str(meta.get("scene") or meta.get("scene_variant") or zp.stem)
    fov = float(meta.get("fov_deg") or d["config"]["camera"].get("horizontal_fov_degrees", 90.0))
    cls = str(meta.get("setting_class") or zp.stem.split("-")[1])
    return sc, fov, cls


def ingest_val(writer_va: common.ShardWriter) -> set[str]:
    s38_ids: list[str] = []
    if SYNTH38_PATH.exists():
        s38 = json.loads(SYNTH38_PATH.read_text())
        for k in ("worst13", "general_forest10", "hard_rw15"):
            s38_ids.extend(s38.get(k, []))
    s38_set = set(s38_ids)

    all_zips = sorted(VAL749_DIR.glob("*.zip"))
    picked: list[Path] = [VAL749_DIR / f"{eid}.zip" for eid in s38_ids if (VAL749_DIR / f"{eid}.zip").exists()]

    # Add 42 more stratified across fo / ro / wa, favoring <= 95 deg FoV
    rem_by_cls = {"fo": [], "ro": [], "wa": []}
    for zp in all_zips:
        if zp.stem in s38_set:
            continue
        cls = zp.stem.split("-")[1]
        if cls in rem_by_cls:
            _, fov, _ = _extract_val_scene(zp)
            rem_by_cls[cls].append((fov, zp))

    rng = np.random.default_rng(1234)
    quotas = {"ro": 16, "fo": 14, "wa": 12}
    for cls, q in quotas.items():
        items = rem_by_cls[cls]
        low = [z for fov, z in items if fov <= 95.0]
        high = [z for fov, z in items if fov > 95.0]
        rng.shuffle(low)
        rng.shuffle(high)
        n_low = min(len(low), int(round(q * 0.65)))
        chosen = low[:n_low] + high[: (q - n_low)]
        picked.extend(chosen[:q])

    picked = picked[:80]
    val_scenes: set[str] = set()
    print(f"Packing {len(picked)} held-out synthetic val episodes...")
    for zp in picked:
        ep = vd.read_episode(zp)
        cfg320, f320 = ep.adapt((320, 240))
        f320 = np.asarray(f320, dtype=np.uint8)
        if f320.ndim == 4 and f320.shape[-1] == 3:
            f320 = np.stack([cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY) for fr in f320], axis=0)
        elif f320.ndim == 4 and f320.shape[-1] == 1:
            f320 = f320[..., 0]
        scene_raw, fov_deg, _ = _extract_val_scene(zp)
        val_scenes.add(scene_raw)
        T_cam_imu = np.array(cfg320["T_cam_imu"], dtype=np.float64)
        T_body_cam = np.linalg.inv(T_cam_imu)
        cfg = {
            **cfg320,
            "frame_rate_hz": 20.0,
            "num_frames": int(len(ep.frame_times)),
            "T_body_camera": T_body_cam.tolist(),
            "imu": ep.config.get("imu", SYNTH_IMU_NOISE),
            "episode_name": zp.stem,
        }
        writer_va.add_episode(
            ep_id=zp.stem, split="val", domain="synth", source="val749",
            scene_id=f"synth_{scene_raw}", frames=f320,
            frame_times=np.asarray(ep.frame_times, dtype=np.float64),
            imu=np.asarray(ep.imu, dtype=np.float64),
            ground_truth=np.asarray(ep.ground_truth, dtype=np.float64),
            T_body_camera=T_body_cam, T_cam_imu=T_cam_imu,
            intrinsics=(float(cfg320["fx"]), float(cfg320["fy"]), float(cfg320["cx"]), float(cfg320["cy"])),
            dup_indices=np.array([], dtype=np.int32), config_dict=cfg,
            is_degraded=False, fov_deg=float(fov_deg),
        )
    print(f"Packed val synth: {len(writer_va.metas)} episodes across {len(val_scenes)} unique scenes")
    return val_scenes


def select_stage3_train_targets(df: pd.DataFrame, val_scenes: set[str]) -> dict[str, dict[str, dict]]:
    va_all = set(df[df["split"] == "val"]["scene"].dropna()) | val_scenes
    tr = df[(df["split"] == "train") & (~df["scene"].isin(va_all))].copy()
    tr["fov_bucket"] = np.where(tr["fov_deg"] <= 95.0, "low", "high")

    quotas = {
        ("forest", "low"): 110, ("forest", "high"): 90,
        ("room", "low"): 110, ("room", "high"): 90,
        ("warehouse", "low"): 55, ("warehouse", "high"): 45,
    }
    remaining = dict(quotas)
    selected: dict[str, dict[str, dict]] = {}  # shard -> {ep_id: row_dict}

    # Greedy shard selection: always pick shard giving most needed episodes (prefer train-0000 first if cached)
    by_shard = {sh: grp for sh, grp in tr.groupby("shard")}
    ordered_shards = sorted(by_shard.keys())
    if "shards/train-0000.tar" in ordered_shards:
        ordered_shards.remove("shards/train-0000.tar")
        ordered_shards.insert(0, "shards/train-0000.tar")

    rng = np.random.default_rng(2026)
    while sum(remaining.values()) > 0 and ordered_shards:
        best_sh = None
        best_gain = -1
        for sh in ordered_shards:
            grp = by_shard[sh]
            gain = 0
            for (sc_cls, fb), need in remaining.items():
                if need > 0:
                    gain += min(need, int(((grp["setting_class"] == sc_cls) & (grp["fov_bucket"] == fb)).sum()))
            if gain > best_gain:
                best_gain = gain
                best_sh = sh
                if sh == "shards/train-0000.tar" and gain > 0:
                    break
        if best_sh is None or best_gain <= 0:
            break
        ordered_shards.remove(best_sh)
        grp = by_shard[best_sh].sample(frac=1.0, random_state=int(rng.integers(0, 10**6)))
        picks = {}
        for _, row in grp.iterrows():
            key = (row["setting_class"], row["fov_bucket"])
            if remaining.get(key, 0) > 0:
                picks[row["id"]] = row.to_dict()
                remaining[key] -= 1
        if picks:
            selected[best_sh] = picks
    print(f"Selected {sum(len(v) for v in selected.values())} train synth episodes across {len(selected)} shards; remaining={remaining}")
    return selected


def ingest_stage3_train(tok: str | None, selected: dict[str, dict[str, dict]], writer_tr: common.ShardWriter) -> None:
    keys = ("jpg_offsets.npy", "frame_times.npy", "imu.npy", "gt.npy", "jpg.bin", "json")
    for idx_sh, (shard_rel, targets) in enumerate(selected.items(), 1):
        print(f"[{idx_sh}/{len(selected)}] Fetching {shard_rel} ({len(targets)} picks)...")
        tar_p = hf_hub_download("SentientNapkin/viobench-stage3", shard_rel, repo_type="dataset", token=tok, cache_dir=str(HF_CACHE))
        try:
            cur_id = None
            bufs: dict[str, bytes] = {}

            def flush(eid: str | None, bdict: dict[str, bytes]) -> None:
                if eid is None or eid not in targets:
                    return
                row = targets[eid]
                meta_j = json.loads(bdict["json"])
                off = np.load(io.BytesIO(bdict["jpg_offsets.npy"]))
                jbin = bdict["jpg.bin"]
                n_fr = len(off) - 1
                frames = np.empty((n_fr, 240, 320), dtype=np.uint8)
                for k in range(n_fr):
                    im = cv2.imdecode(np.frombuffer(jbin[off[k]:off[k + 1]], np.uint8), cv2.IMREAD_GRAYSCALE)
                    frames[k] = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)

                ft = np.load(io.BytesIO(bdict["frame_times.npy"])).astype(np.float64)
                imu = np.load(io.BytesIO(bdict["imu.npy"])).astype(np.float64)
                gt = np.load(io.BytesIO(bdict["gt.npy"])).astype(np.float64)
                fov_deg = float(meta_j.get("fov_deg") or row["fov_deg"])
                fx = fy = float(160.0 / np.tan(np.radians(fov_deg) / 2.0))
                cx, cy = 159.5, 119.5

                # Sanity check gravity
                idx_g = np.clip(np.searchsorted(gt[:, 0], imu[:200, 0]) - 1, 0, len(gt) - 1)
                g_mean = (common.q_xyzw_to_R(gt[idx_g, 4:8]) @ imu[:200, 1:4, None])[..., 0].mean(0)
                assert g_mean[2] > 6.5, f"{eid} synth gravity fail: {g_mean}"

                cfg = {
                    "width": 320,
                    "height": 240,
                    "fx": fx,
                    "fy": fy,
                    "cx": cx,
                    "cy": cy,
                    "frame_rate_hz": 20.0,
                    "num_frames": int(n_fr),
                    "T_cam_imu": SYNTH_T_CAM_IMU.tolist(),
                    "T_body_camera": SYNTH_T_BODY_CAM.tolist(),
                    "imu": SYNTH_IMU_NOISE,
                    "episode_name": eid,
                }
                scene_raw = str(meta_j.get("scene") or row["scene"])
                writer_tr.add_episode(
                    ep_id=eid, split="train", domain="synth", source="stage3",
                    scene_id=f"synth_{scene_raw}", frames=frames, frame_times=ft,
                    imu=imu, ground_truth=gt,
                    T_body_camera=SYNTH_T_BODY_CAM, T_cam_imu=SYNTH_T_CAM_IMU,
                    intrinsics=(fx, fy, cx, cy),
                    dup_indices=np.array([], dtype=np.int32), config_dict=cfg,
                    is_degraded=False, fov_deg=fov_deg,
                )

            with tarfile.open(tar_p, "r") as tf:
                for m in tf:
                    hit = next(((m.name[: -len(e) - 1], e) for e in keys if m.name.endswith("." + e)), None)
                    if hit is None:
                        continue
                    eid, ext = hit
                    if cur_id is not None and eid != cur_id:
                        flush(cur_id, bufs)
                        bufs = {}
                    cur_id = eid
                    if eid in targets:
                        bufs[ext] = tf.extractfile(m).read()
                flush(cur_id, bufs)
        finally:
            _unlink_hf_blob(tar_p)


if __name__ == "__main__":
    tok = get_token()
    os.environ["HF_HOME"] = str(HF_CACHE)
    META_DIR.mkdir(parents=True, exist_ok=True)

    writer_va = common.ShardWriter(OUT_ROOT, "val/synth", max_episodes=55)
    val_scenes = ingest_val(writer_va)

    df = pd.read_csv(hf_hub_download("SentientNapkin/viobench-stage3", "manifest.csv", repo_type="dataset", token=tok, cache_dir=str(HF_CACHE)))
    selected = select_stage3_train_targets(df, val_scenes)

    writer_tr = common.ShardWriter(OUT_ROOT, "train/synth", max_episodes=55)
    ingest_stage3_train(tok, selected, writer_tr)

    all_rows = writer_tr.close() + writer_va.close()
    meta_out = META_DIR / "synth.jsonl"
    with open(meta_out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"DONE Synth: total={len(all_rows)} episodes -> {meta_out}")
