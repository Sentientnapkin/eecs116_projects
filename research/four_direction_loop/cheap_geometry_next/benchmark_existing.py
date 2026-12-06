#!/usr/bin/env python3
"""Bounded Wasm-fuel microbenchmark of existing smallnet inference blocks.

This measures the generated int16-SIMD model and both 64x48 / 32x24 grayscale
preprocessing calls. It does not evaluate tracks, mutate VIO sources, or access
competition evaluation data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
G3 = Path("/data/backups/rganapa/Sebastian/gen3")
SMALLNET = G3 / "agents/smallnet"
TOOLS = SMALLNET / "tools"
RUNS = SMALLNET / "runs"
WASI_CC = Path("/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/bin/clang")
VIO_PY = Path("/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python")
MODELS = ("C_lo32_kd1", "C32c_kd", "A2_kd")
FUEL_BUDGET = 1_000_000


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def measure(model: str, out: Path, calib_flights: int) -> dict:
    sys.path.insert(0, str(TOOLS))
    import mksn

    run = RUNS / model
    for p in (run / "best.pt", run / "result.json"):
        if not p.is_file():
            raise FileNotFoundError(p)
    original_calib = mksn.calib
    mksn.calib = lambda net, cfg, nfl=calib_flights: original_calib(net, cfg, nfl=calib_flights)
    block, info = mksn.gen(str(run), 120e3, q16=1, headroom=1.1)
    mksn.calib = original_calib
    model_dir = out / model
    model_dir.mkdir(parents=True, exist_ok=True)
    block_path = model_dir / "generated_block.c"
    block_path.write_text(block)
    image = "static uint8_t img[230400];"
    src = ["#include <stdint.h>", "#include <math.h>", "#include <string.h>",
           "#include <wasm_simd128.h>", block, image,
           "__attribute__((export_name(\"init\"))) void init(void) { uint32_t s=1; for(int i=0;i<230400;i++){s=s*1103515245u+12345u;img[i]=s>>24;} double c=cos(0.03),q=sin(0.03); double R[9]={c,0,q,0,1,0,-q,0,c}; for(int i=0;i<9;i++) sn_Rc[i]=R[i]; sn_fx320=160;sn_cx320=159.5;sn_cy320=119.5;for(int i=0;i<19;i++)sn_vec[i]=0.1f*i;}",
           "__attribute__((export_name(\"gray0\"))) void gray0(void){sn_gray(img,sn_g0);}",
           "__attribute__((export_name(\"gray5\"))) void gray5(void){sn_gray(img,sn_g5);}",
           "__attribute__((export_name(\"step\"))) int step(int k){return sn_step(k);}",
           "int main(void){return 0;}"]
    src_path = model_dir / "bench.c"; wasm_path = model_dir / "bench.wasm"
    src_path.write_text("\n".join(src))
    c = subprocess.run([str(WASI_CC), "-O3", "-msimd128", "-mexec-model=reactor", "-o", str(wasm_path), str(src_path), "-lm"],
                       capture_output=True, text=True)
    if c.returncode:
        raise RuntimeError(f"WASI compile failed for {model}: {c.stderr[-3000:]}")
    wasmtime_code = r'''
import json, sys, wasmtime
cfg=wasmtime.Config(); cfg.consume_fuel=True
engine=wasmtime.Engine(cfg); store=wasmtime.Store(engine); store.set_fuel(10**12)
wasi=wasmtime.WasiConfig(); store.set_wasi(wasi)
linker=wasmtime.Linker(engine); linker.define_wasi()
mod=wasmtime.Module.from_file(engine,sys.argv[1]); inst=linker.instantiate(store,mod); ex=inst.exports(store)
ex['init'](store)
def used(fn,*args):
    before=store.get_fuel(); fn(store,*args); return before-store.get_fuel()
gray0=used(ex['gray0']); gray5=used(ex['gray5']); steps=[]; k=0
while True:
    before=store.get_fuel(); done=ex['step'](store,k); steps.append(before-store.get_fuel()); k+=1
    if done: break
print(json.dumps({'gray_frame0':gray0,'gray_frame5':gray5,'step_fuels':steps}))
'''
    w = subprocess.run([str(VIO_PY), "-c", wasmtime_code, str(wasm_path)], capture_output=True, text=True)
    if w.returncode:
        raise RuntimeError(f"Wasmtime run failed for {model}: {w.stderr[-3000:]}")
    raw = json.loads(w.stdout)
    sched = info["sched"]
    steps = raw["step_fuels"]
    if len(sched) != len(steps):
        raise RuntimeError(f"{model}: generated schedule / measured step count mismatch")
    component = {}
    for item, fuel in zip(sched, steps):
        name = item[0]
        component[name] = component.get(name, 0) + int(fuel)
    gray_total = int(raw["gray_frame0"] + raw["gray_frame5"])
    neural_total = int(sum(steps))
    total = gray_total + neural_total
    result = {
        "model": model,
        "model_config": json.loads((run / "result.json").read_text()).get("cfg"),
        "weights_sha256": sha(run / "best.pt"),
        "generated_block_sha256": sha(block_path),
        "wasm_sha256": sha(wasm_path),
        "calibration_subset_flights": calib_flights,
        "quantization": "existing mksn q16 WASM-SIMD path, headroom=1.1",
        "gray_frame0_fuel": int(raw["gray_frame0"]),
        "gray_frame5_fuel": int(raw["gray_frame5"]),
        "preprocessing_two_frame_fuel": gray_total,
        "neural_step_fuel": neural_total,
        "neural_component_fuel": component,
        "step_count": len(steps),
        "max_microstep_fuel": max(steps),
        "total_two_frame_inference_fuel": total,
        "fuel_budget": FUEL_BUDGET,
        "fits_1M_including_two_gray_frames": total <= FUEL_BUDGET,
        "margin_to_1M": FUEL_BUDGET - total,
        "inference_only_fits_1M_excluding_image_preprocess": neural_total <= FUEL_BUDGET,
    }
    atomic_json(model_dir / "result.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--calibration-flights", type=int, default=6)
    args = ap.parse_args()
    if not 1 <= args.calibration_flights <= 6:
        raise SystemExit("CPU calibration is bounded to at most six validation flights")
    for p in (WASI_CC, VIO_PY):
        if not p.exists(): raise SystemExit(f"missing toolchain path {p}")
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"status": "running", "models": [], "budget_fuel": FUEL_BUDGET,
              "workers": 1, "test745_accessed": False, "server_evaluation": False}
    atomic_json(args.out / "status.json", result)
    for model in MODELS:
        result["models"].append(measure(model, args.out, args.calibration_flights))
        atomic_json(args.out / "status.json", result)
    result["status"] = "complete"
    atomic_json(args.out / "results.json", result)
    atomic_json(args.out / "status.json", result)
    print(json.dumps({"status": result["status"], "models": [
        {k: m[k] for k in ("model", "preprocessing_two_frame_fuel", "neural_step_fuel",
                           "total_two_frame_inference_fuel", "fits_1M_including_two_gray_frames")}
        for m in result["models"]]}, indent=2))


if __name__ == "__main__":
    main()
