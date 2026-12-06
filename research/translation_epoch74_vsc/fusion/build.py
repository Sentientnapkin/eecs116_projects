#!/usr/bin/env python3
"""Build the opt-in local relative-translation consumer from the pinned r2 source."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R2 = ROOT / "eecs116_vio/agents/exp/r2-fuelexact"
SEBASTIAN = ROOT.parent


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one r2 hook for {old!r}")
    return source.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--base", choices=("r2", "snace_vsc"), default="r2")
    parser.add_argument("--clone-every", type=int, choices=(1, 2, 4, 5, 10), default=10)
    args = parser.parse_args()
    build_dir = args.build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    if args.base == "snace_vsc":
        source_path = ROOT / "Final Project/classical_vio/snace_vsc/solution.c"
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != "a2c98f98258878b33ec79cfcc3011b9458c9d4155b409f7e676e9757ba2f6bfc":
            raise RuntimeError("production source does not match pinned SHA-256")
        source = source_path.read_text()
        
        flags = []
    else:
        source = (R2 / "r2.c").read_text()
        flags = (R2 / "src/flags.txt").read_text().split()
        flags = [f for f in flags if f.split("=")[0] not in {"AN_ACE", "CLONE_EVERY"}]
        flags.append("AN_ACE=0")
    replacements = (
        ("static double last_t;", "static double last_t, dt_frame_time;"),
        ("double R[9], p[3]; } Clone;", "double R[9], p[3], dt_time; } Clone;"),
        ("clones[nclones].id = clone_counter++;",
         "clones[nclones].id = clone_counter++;\n    clones[nclones].dt_time = dt_frame_time;"),
        ("/* config: {\"width\",",
         '#include "bridge.h"\n\n/* config: {"width",'),
        ("    initialized = 0;\n#if HARDEN",
         "    initialized = 0;\n    memset(&dt_factor, 0, sizeof dt_factor);\n#if HARDEN"),
        ("int32_t imu_count, double *out) {\n#if HARDEN",
         "int32_t imu_count, double *out) {\n    dt_frame_time = t;\n#if HARDEN"),
        ("    vision(frame);", "    dt_apply(t);\n    vision(frame);"),
    )
    for old, new in replacements:
        source = replace_once(source, old, new)
    (build_dir / "solution.c").write_text(source)
    shutil.copyfile(HERE / "bridge.h", build_dir / "bridge.h")
    shutil.copyfile(ROOT / "research/single_model/linejac/CMakeLists.txt",
                    build_dir / "CMakeLists.txt")
    if args.base != "snace_vsc":
        flags.append(f"CLONE_EVERY={args.clone_every}")
    toolchain = SEBASTIAN / "tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake"
    native = "/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native"
    subprocess.run([
        "cmake", "-S", str(build_dir), "-B", str(build_dir / "out"),
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", f"-DVIOBENCH_NATIVE_DIR={native}",
        "-DCMAKE_C_FLAGS=" + " ".join("-D" + flag for flag in flags),
    ], check=True)
    subprocess.run(["cmake", "--build", str(build_dir / "out"), "--parallel", "1"], check=True)


if __name__ == "__main__":
    main()
