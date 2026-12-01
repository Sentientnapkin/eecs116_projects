#!/usr/bin/env python3
"""Build matched r2 MSCKF control and live compact translation WASMs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
R2 = ROOT / "eecs116_vio/agents/exp/r2-fuelexact"
CK = RESEARCH / "compact_translation_training/artifacts_gpu3072"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one r2 hook for {old!r}")
    return source.replace(old, new, 1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out, span, enabled, sigma, fallback=0):
    out.mkdir(parents=True, exist_ok=True)
    source_path = R2 / "r2.c"
    source = source_path.read_text()
    # Take the reviewed measurement Jacobian and exact timestamp policy.
    bridge = (RESEARCH / "depth_translation_fusion/bridge.h").read_text()
    bridge = bridge.replace("VIOBENCH_EXPORT(dt_queue)\nint32_t", "static int32_t")
    bridge = bridge.replace("VIOBENCH_EXPORT(dt_status)\nint32_t", "static int32_t")
    (out / "bridge.h").write_text(bridge)
    replacements = (
        ("static double last_t;", "static double last_t, dt_frame_time;"),
        ("double R[9], p[3]; } Clone;", "double R[9], p[3], dt_time; } Clone;"),
        ("clones[nclones].id = clone_counter++;",
         "clones[nclones].id = clone_counter++;\n    clones[nclones].dt_time = dt_frame_time;"),
        ('/* config: {"width",',
         '#if RT_ENABLE\n#include "bridge.h"\n#include "runtime.h"\n#endif\n\n/* config: {"width",'),
        ("    initialized = 0;\n#if HARDEN",
         "    initialized = 0;\n#if RT_ENABLE\n    memset(&dt_factor, 0, sizeof dt_factor);"
         "\n    memset(&rt, 0, sizeof rt);\n#endif\n#if HARDEN"),
        ("int32_t imu_count, double *out) {\n#if HARDEN",
         "int32_t imu_count, double *out) {\n    dt_frame_time = t;\n#if HARDEN"),
        ("        write_state(out);",
         "#if RT_ENABLE\n        rt_step(t, frame, imu, imu_count);\n#endif\n        write_state(out);"),
        ("#if HARDEN\n    hz_watch();\n#endif\n    write_state(out);",
         "#if RT_ENABLE\n    rt_step(t, frame, imu, imu_count);\n#endif"
         "\n#if HARDEN\n    hz_watch();\n#endif\n    write_state(out);"),
    )
    for old, new in replacements:
        source = replace_once(source, old, new)
    (out / "solution.c").write_text(source)
    cmake = (RESEARCH / "single_model/linejac/CMakeLists.txt").read_text()
    weights = CK / "wasm/translation/weights.h"
    if enabled:
        train = json.loads((CK / "status.json").read_text())
        if train["status"] != "completed" or train["best_epoch"] != 20:
            raise RuntimeError("expected completed compact epoch-20 checkpoint")
        shutil.copyfile(weights, out / "weights.h")
        shutil.copyfile(HERE / "runtime.h", out / "runtime.h")
        shutil.copyfile(RESEARCH / "compact_measurement_cnn/inference.c", out / "inference.c")
        norm = json.loads((CK / "provenance.json").read_text())["normalization"]
        header = []
        for key in ("aux_mean", "aux_std", "label_mean", "label_std"):
            values = ", ".join(f"{x:.9e}f" for x in norm[key])
            header.append(f"static const float rt_{key}[] = {{{values}}};")
        (out / "normalization.h").write_text("\n".join(header) + "\n")
        cmake += "\ntarget_sources(solution PRIVATE inference.c)\n"
        cmake += 'set_source_files_properties(inference.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")\n'
    (out / "CMakeLists.txt").write_text(cmake)
    flags = (R2 / "src/flags.txt").read_text().split()
    flags = [f for f in flags if f.split("=")[0] not in {"AN_ACE", "CLONE_EVERY"}]
    flags += ["AN_ACE=0", f"CLONE_EVERY={span}", f"RT_SPAN={span}",
              f"RT_ENABLE={int(enabled)}", f"RT_SIGMA={sigma}", "RT_TRACE=1"]
    if fallback:
        flags.append(f"RT_FALLBACK={fallback}")
    toolchain = ROOT.parent / "tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake"
    native = "/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native"
    with (out / "build.log").open("w") as log:
        for command in (
            ["cmake", "-S", str(out), "-B", str(out / "out"),
             f"-DCMAKE_TOOLCHAIN_FILE={toolchain}", f"-DVIOBENCH_NATIVE_DIR={native}",
             "-DCMAKE_C_FLAGS=" + " ".join("-D" + flag for flag in flags)],
            ["cmake", "--build", str(out / "out"), "--parallel", "1"],
        ):
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    wasm = out / "out/solution.wasm"
    receipt = {"artifact": str(wasm), "wasm_sha256": digest(wasm),
               "r2_source_sha256": digest(source_path), "flags": flags,
               "weights_header_sha256": digest(weights) if enabled else None,
               "checkpoint_sha256": digest(CK / "weights_best.pt") if enabled else None}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return wasm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span", type=int, choices=(5, 10), default=5)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--fallbacks", action="store_true",
                        help="build the two fallback variants in separate directories")
    args = parser.parse_args()
    if not 0 < args.sigma <= 1:
        parser.error("--sigma must be in (0,1] meters")
    variants = (("fallback_support", True, 1), ("fallback_visual", True, 2)) if args.fallbacks else (
        ("control", False, 0), ("compact", True, 0)
    )
    for name, enabled, fallback in variants:
        print(build(HERE / f"k{args.span}" / name, args.span, enabled,
                    args.sigma, fallback), flush=True)


if __name__ == "__main__":
    main()
