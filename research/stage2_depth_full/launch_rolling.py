#!/usr/bin/env python3
"""Start the two-GPU rolling depth queue in a detached session."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-per-gpu", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    pid_file = HERE / "rolling_render.pid"
    if pid_file.exists():
        pid = int(pid_file.read_text())
        cmdline = Path(f"/proc/{pid}/cmdline")
        if cmdline.exists() and str(HERE / "rolling_render.py").encode() in cmdline.read_bytes():
            print(json.dumps({"status": "already_running", "pid": pid}))
            return
    output = HERE / "rolling_render.log"
    with output.open("ab", buffering=0) as log:
        job = subprocess.Popen([
            sys.executable, "-u", str(HERE / "rolling_render.py"),
            "--workers-per-gpu", str(args.workers_per_gpu),
        ], start_new_session=True, stdin=subprocess.DEVNULL, stdout=log,
           stderr=subprocess.STDOUT, close_fds=True)
    pid_file.write_text(f"{job.pid}\n")
    time.sleep(1)
    if job.poll() is not None:
        raise SystemExit(f"queue exited during startup ({job.returncode}); see {output}")
    print(json.dumps({"status": "started", "pid": job.pid, "log": str(output)}))


if __name__ == "__main__":
    main()
