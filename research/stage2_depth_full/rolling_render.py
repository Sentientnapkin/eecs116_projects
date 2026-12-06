#!/usr/bin/env python3
"""Pre-render full-stage depth shards from completed translation metadata."""
import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from data_pipeline import BASE, HERE, PILOT, atomic, metadata_json, sha

STATUS = HERE / "rolling_render_status.json"
STOP = HERE / "STOP_ROLLING"
BYTES_RESERVED_PER_JOB = 20_000_000
LOCKS = {
    5: "/tmp/stage1_20261128_gpu5.lock",
    7: "/tmp/vio_translation_full_gpu7.lock",
}


def gpu_state():
    lines = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True)
    return {v[0]: v[1:] for v in (
        tuple(int(x.strip()) for x in line.split(",")) for line in lines.splitlines()
    )}


def acquire(path):
    handle = Path(path).open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def read(path):
    return json.loads(Path(path).read_text())


def label_ok(folder, eid, key=None):
    npz, receipt = (folder / f"{eid}{suffix}" for suffix in (".npz", ".json"))
    if not npz.is_file() or not receipt.is_file():
        return False
    row = read(receipt)
    if row.get("id") != eid or row.get("split") != "train":
        return False
    if key is not None and row.get("asset_key") != key:
        return False
    if sha(npz) != row.get("label_sha256"):
        return False
    with np.load(npz, allow_pickle=False) as data:
        return (data["rgb"].shape == data["depth"].shape == (20, 96, 128)
                and data["K"].shape == (3, 3)
                and np.isfinite(data["depth"][data["valid"]]).all())


def load_roster(config):
    fixed = read(PILOT / "manifest_v2.json")
    heldout = {row["asset_key"] for row in fixed["val_membership"]}
    if len(heldout) != 8:
        raise ValueError("expected eight held-out assets")
    protected = set()
    for name in ("screen_manifest.json", "confirm_manifest.json"):
        path = BASE / "gen3/research/round4_20261127/strong" / name
        protected.update(row["id"] for row in read(path))
    cache = Path(config["cache_root"])
    roster = {}
    with (cache / "train_meta.jsonl").open() as raw:
        for line in raw:
            row = json.loads(line)
            eid = row["id"]
            if (row.get("split") == "train" and eid not in protected
                    and eid.startswith(("s3v3tr-", "s3tr-"))
                    and (cache / "train" / f"{eid}.npz").is_file()):
                roster[eid] = row
    aliases = {}
    for row in fixed["train_membership"] + fixed["val_membership"]:
        raw = Path(row.get("asset_source", "")).name
        if raw:
            aliases[raw] = row["asset_key"]
    return roster, heldout, aliases


def already_labeled(eid, folder, fixed_ids):
    # Existing immutable subset labels are checked by the original full-stage
    # finalizer. Rolling outputs are hash-checked on restart before reuse.
    return eid in fixed_ids or label_ok(folder, eid) or label_ok(PILOT / "out", eid)


@lru_cache(maxsize=512)
def mesh_key(mesh):
    return "sha256:" + sha(mesh)


def render(eid, roster, heldout, aliases, cfg, gpu, logs):
    paths = Path(cfg["translation_metadata_dir"]) / "train"
    source = paths / f"{eid}.metadata.zip"
    receipt = read(paths / f"{eid}.source.json")
    if (receipt.get("id") != eid or receipt.get("split") != "train"
            or sha(source) != receipt.get("metadata_zip_sha256")):
        raise ValueError("translation metadata receipt mismatch")
    ep = metadata_json(source)
    if ep.get("name") != eid:
        raise ValueError("translation metadata episode mismatch")
    meta = ep["meta"]
    scene = str(meta.get("flight", {}).get("glb")
                or meta.get("spawn", {}).get("scene") or "").removeprefix("conta:")
    mesh = Path(scene)
    if not mesh.is_file():
        mesh = BASE / "gen/conta" / scene
    if not scene or not mesh.is_file():
        return "asset_unavailable", 0
    key = aliases.get(scene)
    if key is None:
        key = mesh_key(mesh.resolve())
    if key in heldout:
        return "heldout_asset", 0
    folder = Path(cfg["data_root"]) / "train"
    if label_ok(folder, eid, key) or label_ok(PILOT / "out", eid, key):
        return "reused", 0
    request = logs / f"{eid}.request.json"
    row = dict(roster[eid], split="train", asset_key=key, metadata=str(source))
    atomic(request, {"row": row, "metadata": str(source), "out": str(folder)})
    info = cfg["render"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDAARCHS=info["cuda_archs"],
               CONTA_CACHE=info["conta_cache"], HYPERLUX_CACHE_DIR=info["hyperlux_cache_dir"],
               XDG_CACHE_HOME=info["xdg_cache_home"], HF_HOME=info["hf_home"],
               OMP_NUM_THREADS=info["omp_num_threads"],
               PATH=info["path_prefix"] + ":" + os.environ.get("PATH", ""))
    with (logs / f"{eid}.log").open("ab") as log:
        subprocess.run([info["python"], "-u", str(HERE / "render_worker.py"),
                        "--request", str(request)],
                       env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=1200, check=True)
    if not label_ok(folder, eid, key):
        raise ValueError("render output parity or receipt check failed")
    return "rendered", (folder / f"{eid}.npz").stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-per-gpu", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    cfg = read(HERE / "config.json")
    gate = cfg["capacity_gate"]
    subprocess.run([sys.executable, gate, "check"], check=True)
    reserve = read_reservation(gate, cfg["reservation_name"])
    if reserve < cfg["reservation_bytes"]:
        raise RuntimeError("existing depth reservation is missing")
    lock = acquire(HERE / "data.lock")
    if lock is None:
        raise RuntimeError("another depth data writer holds data.lock")
    logs = HERE / "rolling_render_logs"
    logs.mkdir(exist_ok=True)
    roster, heldout, aliases = load_roster(cfg)
    expanded = read(HERE / "dataset_manifest_expanded.json")
    fixed = {r["id"] for r in expanded["splits"]["train"]}
    folder = Path(cfg["data_root"]) / "train"
    retries, stats = Counter(), Counter()
    assigned, queue, seen, leases = {}, deque(), set(), {}
    last_scan = last_gate = 0.0
    stopping = None
    parallel = args.workers_per_gpu
    translation_status = cfg["orchestration"]["translation_status"]
    receipts = Path(cfg["translation_metadata_dir"]) / "train"
    start_size = sum(p.stat().st_size for p in HERE.rglob("*") if p.is_file())
    try:
        with ThreadPoolExecutor(max_workers=parallel * len(LOCKS)) as pool:
            while True:
                now = time.monotonic()
                if STOP.exists() or (HERE / "STOP").exists():
                    stopping = "stop_requested"
                if read(translation_status)["status"] == "data_ready":
                    stopping = "handoff_full_depth"
                if not stopping and now - last_gate >= 60:
                    capacity = subprocess.run([sys.executable, gate, "check"], capture_output=True)
                    if capacity.returncode:
                        stopping = "capacity_gate"
                    last_gate = now
                if not stopping and now - last_scan >= 30:
                    for source in sorted(receipts.glob("*.source.json")):
                        eid = source.name.removesuffix(".source.json")
                        if eid in seen or eid not in roster:
                            continue
                        seen.add(eid)
                        if already_labeled(eid, folder, fixed):
                            stats["reused"] += 1
                        else:
                            queue.append(eid)
                    last_scan = now
                active = Counter(gpu for _, gpu in assigned.values())
                if not stopping and queue:
                    observed = gpu_state()
                    for gpu, path in LOCKS.items():
                        used, free, util = observed[gpu]
                        if gpu not in leases and used < 5000 and util < 15:
                            handle = acquire(path)
                            if handle is not None:
                                leases[gpu] = handle
                        if gpu not in leases or free < 8192:
                            continue
                        # First qualify each card with one successful render.
                        slots = parallel if stats[f"gpu{gpu}_rendered"] else 1
                        while queue and active[gpu] < slots:
                            budget = cfg["data"]["max_materialized_bytes"]
                            bound = (start_size + stats["new_bytes"]
                                     + (len(assigned) + 1) * BYTES_RESERVED_PER_JOB)
                            if bound > budget:
                                stopping = "depth_disk_cap"
                                break
                            eid = queue.popleft()
                            future = pool.submit(render, eid, roster, heldout, aliases, cfg, gpu, logs)
                            assigned[future] = eid, gpu
                            active[gpu] += 1
                atomic(STATUS, {
                    "status": stopping or ("rendering" if assigned else "waiting"),
                    "pid": os.getpid(), "updated_unix": time.time(),
                    "leased_gpus": sorted(leases), "active_by_gpu": dict(active),
                    "workers_per_gpu": parallel, "eligible_metadata_seen": len(seen),
                    "queued": len(queue), "counts": dict(stats),
                })
                if stopping and not assigned:
                    return
                if not assigned:
                    for lease in leases.values():
                        lease.close()
                    leases.clear()
                    time.sleep(5)
                    continue
                complete, _ = wait(assigned, timeout=5, return_when=FIRST_COMPLETED)
                for future in complete:
                    eid, gpu = assigned.pop(future)
                    try:
                        result, size = future.result()
                    except Exception as exc:
                        retries[eid] += 1
                        with (logs / f"{eid}.log").open("a") as log:
                            print(repr(exc), file=log)
                        if retries[eid] < 2:
                            queue.append(eid)
                        else:
                            stats["failed"] += 1
                    else:
                        stats[result] += 1
                        stats["new_bytes"] += size
                        if result == "rendered":
                            stats[f"gpu{gpu}_rendered"] += 1
    finally:
        for lease in leases.values():
            lease.close()
        lock.close()


def read_reservation(gate, name):
    records = json.loads(subprocess.check_output([sys.executable, gate, "list"], text=True))
    return int(records["reservations"].get(name, {}).get("bytes", 0))


if __name__ == "__main__":
    main()
