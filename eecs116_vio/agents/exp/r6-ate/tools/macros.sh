#!/bin/bash
# macros.sh SRC.c NAME... : effective values of macros under bld.sh's flags
CL=$HOME/ws_r4vsc/build/toolchain/wasi-sdk/bin/clang; S=$1; shift
cp "$S" /tmp/r5dead_m.c
$CL --target=wasm32-wasip1 -msimd128 -O3 -DNDEBUG -I$HOME/ws_r4vsc/runtime/native -dM -E /tmp/r5dead_m.c > /tmp/r5dead_m.txt
for n in "$@"; do grep -E "define $n( |$)" /tmp/r5dead_m.txt; done
