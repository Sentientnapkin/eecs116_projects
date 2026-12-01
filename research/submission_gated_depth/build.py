#!/usr/bin/env python3
"""Build the VIO guest with a live startup gate and embedded metric depth."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "Final Project/classical_vio/snace_vsc"
WORK = ROOT / "research"
CNN = WORK / "depth_wasm_inference"
PATCH = WORK / "vsc_metric_depth/update/generate.py"
SDK = ROOT.parent / "tmp/viobench-toolchain/wasi-sdk"
NATIVE = "/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native"


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Unexpected number of source hooks for {old}")
    return source.replace(old, new)


def build(mode):
    folder = HERE / ("build-" + mode)
    folder.mkdir(exist_ok=True)
    # Reuse the audited depth factor generator with isolated inputs and outputs.
    isolated = folder / "isolated"
    patch_dir = isolated / "research/vsc_metric_depth/update"
    patch_dir.mkdir(parents=True, exist_ok=True)
    base_dir = isolated / "Final Project/classical_vio/snace_vsc"
    base_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE / "solution.c", base_dir / "solution.c")
    shutil.copyfile(PATCH, patch_dir / "generate.py")
    subprocess.run(["python3", str(patch_dir / "generate.py")], check=True)

    source = (patch_dir / "solution.c").read_text()
    source = replace(source, '__attribute__((export_name("depth_buffer"))) float *depth_buffer(void) { return md_buffer; }\n', "")
    source = replace(source, '__attribute__((export_name("depth_set"))) void depth_set(int64_t t) { md_stamp=t; }\n', "")
    source = replace(source, "static void add_clone(void) {", '#include "gated_depth.h"\n\nstatic void add_clone(void) {')
    source = replace(source, "md_snapshot(clones[nclones].id);", "gd_snapshot(clones[nclones].id);")
    source = replace(source, "    initialized = 0;\n#if HARDEN",
                     "    initialized = 0;\n    gd_reset();\n#if HARDEN")
    source = replace(source, "    imu = hz_filter(imu, &imu_count);\n#endif\n    if (!initialized)",
                     "    imu = hz_filter(imu, &imu_count);\n#endif\n    gd_begin(t, frame, imu, imu_count);\n    if (!initialized)")
    source = replace(source, "write_state(out);\n#if HARDEN",
                     "write_state(out);\n    gd_observe_output(out);\n#if HARDEN", count=2)
    (folder / "solution.c").write_text(source)
    shutil.copyfile(HERE / "gated_depth.h", folder / "gated_depth.h")
    for name in ("inference.c", "weights.h"):
        shutil.copyfile(CNN / name, folder / name)
    cmake = (BASE / "CMakeLists.txt").read_text()
    cmake += '\ntarget_sources(solution PRIVATE inference.c)\n'
    cmake += 'set_source_files_properties(inference.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")\n'
    (folder / "CMakeLists.txt").write_text(cmake)
    flags = f"-DMETRIC_DEPTH_MODE=3 -DMETRIC_DEPTH_SIGMA=0.30 -DGD_TRACE={int(mode != 'release')} -DGD_FORCE={int(mode == 'forced')}"
    subprocess.run(["cmake", "-S", str(folder), "-B", str(folder / "out"),
                    f"-DCMAKE_TOOLCHAIN_FILE={SDK}/share/cmake/wasi-sdk-p1.cmake",
                    f"-DVIOBENCH_NATIVE_DIR={NATIVE}", f"-DCMAKE_C_FLAGS={flags}"], check=True)
    subprocess.run(["cmake", "--build", str(folder / "out"), "--parallel", "1"], check=True)
    name = "snace_vsc_gated_depth" + ("" if mode == "release" else f"_{mode}")
    wasm = HERE / (name + ".wasm")
    shutil.copyfile(folder / "out/solution.wasm", wasm)
    digest = hashlib.sha256(wasm.read_bytes()).hexdigest()
    wasm.with_suffix(".wasm.sha256").write_text(f"{digest}  {wasm.name}\n")
    print(wasm, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("release", "trace", "forced"), default="release")
    build(parser.parse_args().mode)
