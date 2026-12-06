#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
base="$root/Final Project/classical_vio/snace_vsc"
kernels="$root/eecs116_vio/agents/exp/r2-fuelexact/tools"
sdk="$root/../tmp/viobench-toolchain/wasi-sdk"
native=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native
work="$here/build"
mkdir -p "$work"
python3 "$kernels/patch_upd.py" "$base/solution.c" "$work/pass1.c"
python3 "$kernels/patch_gate.py" "$work/pass1.c" "$work/pass2.c"
python3 "$kernels/patch_s.py" "$work/pass2.c" "$work/solution.c"
cp "$base/CMakeLists.txt" "$work/CMakeLists.txt"
flags="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
cmake -S "$work" -B "$work/out" -DCMAKE_TOOLCHAIN_FILE="$sdk/share/cmake/wasi-sdk-p1.cmake" \
    -DVIOBENCH_NATIVE_DIR="$native" -DCMAKE_C_FLAGS="$flags"
cmake --build "$work/out" --parallel 1
cp "$work/out/solution.wasm" "$here/snace_vsc_exact_chain.wasm"
(cd "$here" && sha256sum snace_vsc_exact_chain.wasm > snace_vsc_exact_chain.wasm.sha256)
