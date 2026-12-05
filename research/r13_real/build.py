"""Build helper for r13_real WASM variants using local wasi-sdk toolchain."""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

TC = Path("/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang")
NAT = Path("/data/backups/rganapa/Sebastian/baselines/viobench-e173f4a/viobench/solution/runtime/native")

BASE_MLLVM = ["-mllvm", "-disable-lsr", "-mllvm", "-unroll-threshold=3000", "-mllvm", "-unroll-max-count=16", "-mllvm", "-inline-threshold=1000"]
G38_DEFS = ["P1A_CAL=1", "VVP_DEFER=0", "TA_MODE=0", "GOV_B=3.8e6", "DETECT_MIN_SCORE=100"]


def build_wasm(src, out_wasm, defs=(), mllvm=BASE_MLLVM):
    out_wasm = Path(out_wasm)
    out_wasm.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(defs, dict):
        defs = [f"{k}={v}" for k, v in defs.items()]
    df = [d if d.startswith("-") else f"-D{d}" for d in defs]
    cmd = [
        str(TC), "--target=wasm32-wasip1", f"-I{NAT}",
        "-O3", "-DNDEBUG", "-O2", "-msimd128", "-O3",
        *df, *mllvm,
        "-mexec-model=reactor", "-Wl,--initial-memory=67108864", "-Wl,--strip-debug",
        str(src), "-o", str(out_wasm), "-lm",
    ]
    env = {**os.environ, "TMPDIR": "/data/backups/rganapa/Sebastian/tmp"}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(p.stdout[-2000:] + "\n" + p.stderr[-2000:])
    sha = hashlib.sha256(out_wasm.read_bytes()).hexdigest()[:16]
    return sha, out_wasm.stat().st_size


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2]
    extra = sys.argv[3:]
    sha, sz = build_wasm(src, out, G38_DEFS + extra)
    print(f"BUILT {out} sha={sha} bytes={sz:,}")
