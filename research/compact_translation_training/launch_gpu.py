#!/usr/bin/env python3
"""Freeze a larger local shard cohort and launch resumable GPU training."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
FULL = RESEARCH / "stage2_translation_full"
SMALL = RESEARCH / "stage2_translation_512/data_manifest.json"
OUTPUT = HERE / "artifacts_gpu3072"
MANIFEST = OUTPUT / "data_manifest.json"
WARM = HERE / "artifacts/weights_best.pt"


def read(path):
    return json.loads(path.read_text())


def freeze_snapshot():
    if MANIFEST.exists():
        return
    source = (FULL / "metadata_join_receipt.json").read_bytes()
    receipt = json.loads(source)
    declared = read(FULL / "data_manifest.json")
    if (receipt["membership_sha256"] != declared["membership_sha256"]
            or receipt["test745_opened"] is not False):
        raise ValueError("translation membership mismatch")
    original = read(SMALL)["data_shards"]
    selected = {row["id"]: row for row in original["train"]}
    allowed = set(declared["train_ids"])
    if not selected.keys() <= allowed:
        raise ValueError("base training shard is outside the frozen full membership")
    groups = {scene: [] for scene in ("forest", "room", "warehouse")}
    for eid, row in receipt["records"].items():
        if eid in selected or eid not in allowed or row["split"] != "train":
            continue
        path = (FULL / row["shard_path"]).resolve()
        if not path.is_relative_to(FULL / "data/train") or not path.is_file():
            continue
        groups[row["setting_class"]].append({
            "id": eid, "path": str(path), "sha256": row["shard_sha256"],
            "setting_class": row["setting_class"],
        })
    for rows in groups.values():
        rows.sort(key=lambda row: sha256(("compact-116-" + row["id"]).encode()).digest())
    for index in range(max(map(len, groups.values()))):
        for rows in groups.values():
            if index < len(rows) and len(selected) < 3072:
                row = rows[index]
                selected[row["id"]] = row
        if len(selected) == 3072:
            break
    if len(selected) != 3072 or selected.keys() & {r["id"] for r in original["val"]}:
        raise ValueError("insufficient or overlapping snapshot membership")
    payload = {
        "data_shards": {"train": list(selected.values()), "val": original["val"]},
        "train_class_counts": dict(Counter(r["setting_class"] for r in selected.values())),
        "original_train_flights": len(original["train"]),
        "translation_receipt_snapshot_sha256": sha256(source).hexdigest(),
        "test745_opened": False,
    }
    temporary = MANIFEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(MANIFEST)


def run(gpu):
    with Path(f"/tmp/vio_compact_translation_gpu{gpu}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        usage = subprocess.check_output([
            "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ], text=True)
        memory, utilization = map(int, usage.split(","))
        if memory >= 1024 or utilization >= 10:
            raise RuntimeError(f"GPU {gpu} is occupied ({memory} MiB, {utilization}% utilization)")
        freeze_snapshot()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        subprocess.run([
            sys.executable, "-u", str(HERE / "train.py"), "--device", "cuda",
            "--manifest", str(MANIFEST), "--output", str(OUTPUT), "--warm-start", str(WARM),
            "--batch-size", "512", "--epochs", "20", "--max-seconds", "43200",
        ], env=env, check=True, pass_fds=(lock.fileno(),))
        if read(OUTPUT / "status.json")["status"] == "completed":
            with (OUTPUT / "wasm_verification.jsonl").open("w") as result:
                subprocess.run([
                    sys.executable, str(RESEARCH / "compact_measurement_cnn/verify.py"),
                    "--task", "translation", "--checkpoint", str(OUTPUT / "weights_best.pt"),
                    "--output-dir", str(OUTPUT / "wasm"),
                ], env=env, stdout=result, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=3, choices=(3,))
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.run:
        run(args.gpu)
        return
    with (OUTPUT / "launcher.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(
            [sys.executable, "-u", __file__, "--gpu", str(args.gpu), "--run"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (OUTPUT / "launcher.pid").write_text(f"{process.pid}\n")
    time.sleep(1)
    if process.poll() is not None:
        raise SystemExit(f"GPU launcher exited with {process.returncode}; inspect launcher.log")
    print(json.dumps({"pid": process.pid, "gpu": args.gpu, "output": str(OUTPUT)}))


if __name__ == "__main__":
    main()
