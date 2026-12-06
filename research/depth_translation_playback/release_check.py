#!/usr/bin/env python3
"""Run the existing matched three-flight depth check on a pinned training stage."""
import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("/data/backups/rganapa/Sebastian/gen3/out/keep")
IDS = ["s3v3va-wa-9300313", "s3v3va-ro-9300009", "s3v3va-fo-9300479"]


def atomically_write(path, state):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def compare(out, stage):
    artifacts = HERE.parent / "stage2_depth_full" / "artifacts" / stage
    checkpoint = artifacts / "checkpoint_best.pt"
    status_path = out / "status.json"
    state = {"status": "waiting_for_checkpoint", "stage": stage, "ids": IDS,
             "frames_per_episode": 1200, "split": "local VAL; used for depth model selection",
             "started_unix": time.time(), "episodes": []}
    atomically_write(status_path, state)
    try:
        deadline = time.monotonic() + 4 * 3600
        while time.monotonic() < deadline:
            status = json.loads((artifacts / "training_status.json").read_text())
            if status["status"] == "complete" and checkpoint.is_file():
                break
            if status["status"] in ("failed", "blocked"):
                raise RuntimeError(f"{stage} training reported {status['status']}")
            time.sleep(30)
        else:
            raise TimeoutError(f"{stage} training did not complete before the wait limit")
        sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        state.update(status="running", checkpoint_sha256=sha)
        atomically_write(status_path, state)
        for eid in IDS:
            directory = out / eid
            directory.mkdir(exist_ok=True)
            with (directory / "playback.log").open("w") as log:
                subprocess.run([
                    sys.executable, str(HERE / "playback.py"), str(BASE / f"{eid}.zip"),
                    str(directory), "--frames", "1200", "--stage", stage,
                ], stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
            result_path = directory / "result.json"
            result = json.loads(result_path.read_text())
            if result["checkpoint_sha256"] != sha:
                raise RuntimeError("checkpoint changed across the paired evaluation")
            state["episodes"].append({
                "id": eid, "result": str(result_path), "arm_scores": result["arm_scores"],
                "counts": result["counts"],
            })
            atomically_write(status_path, state)
        state["status"] = "complete"
    except Exception as exc:
        state.update(status="failed", error=repr(exc))
        raise
    finally:
        state["finished_unix"] = time.time()
        atomically_write(status_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("expanded", "full"), default="expanded")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    out = HERE / ("release_check_full" if args.stage == "full" else "release_check")
    out.mkdir(exist_ok=True)
    if args.detach:
        with (out / "launcher.log").open("ab", buffering=0) as log:
            job = subprocess.Popen(
                [sys.executable, "-u", __file__, "--stage", args.stage],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        (out / "launcher.pid").write_text(f"{job.pid}\n")
        print(json.dumps({"pid": job.pid, "status_path": str(out / "status.json")}))
        return
    with (out / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare(out, args.stage)


if __name__ == "__main__":
    main()
