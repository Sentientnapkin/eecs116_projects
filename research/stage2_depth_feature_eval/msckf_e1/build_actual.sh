#!/usr/bin/env bash
# Isolated snace6e1 control/trace build, pinned by the existing published WASM SHA.
set -euo pipefail
cd /data/backups/rganapa/Sebastian/eecs116_projects
HERE=research/stage2_depth_feature_eval/msckf_e1
TC=/data/backups/rganapa/Sebastian/tmp/viobench-toolchain
NAT=/dev/shm/sebastian-vio/viobench/viobench/solution/runtime/native
FLAGS='-DPRIOR_MODE=1 -DSTART_STD=2.0 -DSPEED_STD=1.0 -DAB_ZUPT=0 -DITER_UPD=1 -DINV_LAT=0 -DINV_VZ=0 -DEDGE=0 -DSN=1 -DNS_GCOST=1 -DMAX_CLONES=8 -DMAX_OBS=10 -DAN_ACE=1 -DAN_DTH=4.0 -DAN_CEF=6 -DEDGE=1 -DEDGE_MYTH=10.0'
cp "$HERE/src/baseline.c" "$HERE/baseline/solution.c"
cp "$HERE/src/CMakeLists.base" "$HERE/baseline/CMakeLists.txt"
cp "$HERE/src/solution.c" "$HERE/trace/solution.c"
cp "$HERE/src/CMakeLists.base" "$HERE/trace/CMakeLists.txt"
for variant in baseline trace; do
  vflags="$FLAGS"
  if [ "$variant" = trace ]; then vflags="$vflags -DDEPTH_TRACE=1"; fi
  cmake -S "$HERE/$variant" -B "$HERE/$variant/build" \
    -DCMAKE_TOOLCHAIN_FILE="$TC/wasi-sdk/share/cmake/wasi-sdk-p1.cmake" \
    -DVIOBENCH_NATIVE_DIR="$NAT" -DCMAKE_C_FLAGS="$vflags"
  cmake --build "$HERE/$variant/build" --clean-first
  cp "$HERE/$variant/build/solution.wasm" "$HERE/$variant.wasm"
done
base_hash=$(sha256sum "$HERE/baseline.wasm" | cut -d' ' -f1)
pub_hash=$(sha256sum /data/backups/rganapa/Sebastian/gen3/agents/anchors/builds/snace6e1/solution.wasm | cut -d' ' -f1)
test "$base_hash" = "$pub_hash"
sha256sum "$HERE/baseline.wasm" "$HERE/trace.wasm"
