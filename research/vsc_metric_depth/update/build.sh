#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tool=/data/backups/rganapa/Sebastian/tmp/viobench-toolchain/wasi-sdk/share/cmake/wasi-sdk-p1.cmake
native=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native
python generate.py
for mode in 0 1 2 3; do
 cmake -S . -B "build-$mode" -DCMAKE_TOOLCHAIN_FILE="$tool" -DVIOBENCH_NATIVE_DIR="$native" -DCMAKE_C_FLAGS="-DMETRIC_DEPTH_MODE=$mode"
 cmake --build "build-$mode" -j1
 sha256sum "build-$mode/solution.wasm"
done
