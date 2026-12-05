"""Unpack val_hybrid_v2 tar shards back into standard 640x480 VIOBench .zip episodes."""
import argparse
import concurrent.futures
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np

from viobench.tools.datasets.episode import Episode, FrameSequence
from viobench.tools.datasets.storage import encode_png, write_episode


def _unpack_one(args):
    mp4_bytes, npz_bytes, out_zip = args
    tmp_mp4 = Path(out_zip).with_suffix(".tmp.mp4")
    tmp_npz = Path(out_zip).with_suffix(".tmp.npz")
    tmp_mp4.write_bytes(mp4_bytes)
    tmp_npz.write_bytes(npz_bytes)

    d = np.load(tmp_npz, allow_pickle=False)
    cfg640 = json.loads(str(d["config640_json"]))
    meta = json.loads(str(d["meta_json"]))
    cap = cv2.VideoCapture(str(tmp_mp4))
    frames_320 = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_320.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr_320 = np.stack(frames_320, axis=0)
    ch = int(cfg640["image"]["channels"])
    if ch == 1:
        arr_320 = arr_320.mean(axis=3).round().clip(0, 255).astype(np.uint8)
    if "dup_indices" in d:
        for idx in d["dup_indices"]:
            arr_320[int(idx)] = arr_320[int(idx) - 1]
    arr_640 = np.repeat(np.repeat(arr_320, 2, axis=1), 2, axis=2)

    pngs = [encode_png(arr_640[i]) for i in range(len(arr_640))]
    fseq = FrameSequence(lambda i: arr_640[i], len(arr_640), arr_640.shape[1:], np.uint8, encoded=lambda i: pngs[i])
    ep = Episode(
        name=Path(out_zip).stem,
        config=cfg640,
        frame_times=d["frame_times"],
        frames=fseq,
        imu=d["imu"],
        ground_truth=d["ground_truth"],
        T_body_camera=d["T_body_camera"],
        meta=meta,
    )
    write_episode(ep, out_zip)
    tmp_mp4.unlink(missing_ok=True)
    tmp_npz.unlink(missing_ok=True)
    return Path(out_zip).name


def unpack_tar(tar_path, out_dir, workers=8):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pairs = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            p = Path(m.name)
            pairs.setdefault(p.stem, {})[p.suffix] = tf.extractfile(m).read()
    jobs = [(v[".mp4"], v[".npz"], str(Path(out_dir) / f"{k}.zip")) for k, v in sorted(pairs.items())]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) if False else concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for nm in ex.map(_unpack_one, jobs):
            print("UNPACKED", nm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tar")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    unpack_tar(a.tar, a.out_dir, a.workers)
