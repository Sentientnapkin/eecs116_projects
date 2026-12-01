#!/usr/bin/env python3
"""Build a standalone snace_vsc with a selective compact K5 factor."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
sys.path.insert(0, str(ROOT))
from research.compact_translation_integration.build import replace_once

BASE = ROOT / "Final Project/classical_vio/snace_vsc"
COMPACT = RESEARCH / "compact_translation_integration"
TRAINED = RESEARCH / "compact_translation_training/artifacts_gpu3072"
TOOLCHAIN = ROOT.parent / "tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake"
NATIVE = "/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(trace=False):
    work = HERE / ("trace" if trace else "release")
    work.mkdir(exist_ok=True)
    source = (BASE / "solution.c").read_text()
    changes = (
        ("static double last_t;", "static double last_t, rt_exposure;"),
        ("double R[9], p[3]; } Clone;", "double R[9], p[3], dt_time; } Clone;"),
        ("clones[nclones].id = clone_counter++;",
         "clones[nclones].id = clone_counter++;\n    clones[nclones].dt_time = rt_exposure;"),
        ('/* config: {"width",',
         '#include "bridge.h"\n#include "runtime.h"\n\n/* config: {"width",'),
        ("    initialized = 0;\n#if HARDEN",
         "    initialized = 0;\n    memset(&dt_factor, 0, sizeof dt_factor);"
         "\n    memset(&rt, 0, sizeof rt);\n#if HARDEN"),
        ("int32_t imu_count, double *out) {\n#if HARDEN",
         "int32_t imu_count, double *out) {\n    rt_exposure = t;\n#if HARDEN"),
        ("        write_state(out);",
         "        rt_step(t, frame, imu, imu_count);\n        write_state(out);"),
        ("#if HARDEN\n    hz_watch();\n#endif\n    write_state(out);",
         "    rt_step(t, frame, imu, imu_count);\n#if HARDEN\n    hz_watch();\n#endif\n    write_state(out);"),
    )
    for old, new in changes:
        source = replace_once(source, old, new)
    (work / "solution.c").write_text(source)
    bridge = (RESEARCH / "depth_translation_fusion/bridge.h").read_text()
    bridge = bridge.replace("VIOBENCH_EXPORT(dt_queue)\nint32_t", "static int32_t")
    bridge = bridge.replace("VIOBENCH_EXPORT(dt_status)\nint32_t", "static int32_t")
    (work / "bridge.h").write_text(bridge)
    runtime = (COMPACT / "runtime.h").read_text()
    runtime = runtime[:runtime.index("#if RT_FALLBACK\n/*")]
    runtime = replace_once(runtime, "int frame, samples, has_imu;", "int frame, anchor_frame, samples, has_imu;")
    runtime = replace_once(runtime, "if (rt.frame > 0) {", "if (rt.has_anchor) {")
    runtime = replace_once(runtime, "int frame, anchor_frame, samples, has_imu;",
                           "int frame, anchor_frame, samples, has_imu, has_anchor;")
    shared = (HERE / "schedule.h").read_text()
    (work / "runtime.h").write_text(runtime + shared)
    status = json.loads((TRAINED / "status.json").read_text())
    if status["status"] != "completed" or status["best_epoch"] != 20:
        raise RuntimeError("Expected the previously evaluated compact epoch-20 checkpoint")
    weights = TRAINED / "wasm/translation/weights.h"
    shutil.copyfile(weights, work / "weights.h")
    shutil.copyfile(RESEARCH / "compact_measurement_cnn/inference.c", work / "inference.c")
    normalization = json.loads((TRAINED / "provenance.json").read_text())["normalization"]
    lines = []
    for key in ("aux_mean", "aux_std", "label_mean", "label_std"):
        values = ", ".join(f"{value:.9e}f" for value in normalization[key])
        lines.append(f"static const float rt_{key}[] = {{{values}}};")
    (work / "normalization.h").write_text("\n".join(lines) + "\n")
    cmake = (BASE / "CMakeLists.txt").read_text()
    cmake += "\ntarget_sources(solution PRIVATE inference.c)\n"
    cmake += 'set_source_files_properties(inference.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")\n'
    (work / "CMakeLists.txt").write_text(cmake)
    flags = f"-DRT_SPAN=5 -DRT_SIGMA=0.35 -DRT_TRACE={int(trace)}"
    subprocess.run(["cmake", "-S", str(work), "-B", str(work / "out"),
                    f"-DCMAKE_TOOLCHAIN_FILE={TOOLCHAIN}", f"-DVIOBENCH_NATIVE_DIR={NATIVE}",
                    f"-DCMAKE_C_FLAGS={flags}"], check=True)
    subprocess.run(["cmake", "--build", str(work / "out"), "--parallel", "1"], check=True)
    wasm = HERE / ("snace_vsc_compact_k5_trace.wasm" if trace else "snace_vsc_compact_k5.wasm")
    shutil.copyfile(work / "out/solution.wasm", wasm)
    receipt = {"artifact": wasm.name, "wasm_sha256": digest(wasm), "flags": flags,
               "base_source_sha256": digest(BASE / "solution.c"),
               "baseline_wasm_sha256": digest(BASE / "snace_vsc.wasm"),
               "weights_sha256": digest(weights),
               "checkpoint_sha256": digest(TRAINED / "weights_best.pt")}
    wasm.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(wasm, flush=True)


if __name__ == "__main__":
    build(trace="--trace" in sys.argv)
