#!/bin/bash
# ppcheck.sh SRC.c : preprocess with the same toolchain/flags as bld.sh and report the effective ITER_UPD / GATE2 and
# whether the iterated (pass-1) msckf_update path (the only writer of g_dx) is compiled at all.
CL=$HOME/ws_r4vsc/build/toolchain/wasi-sdk/bin/clang
I=$HOME/ws_r4vsc/runtime/native
cp "$1" /tmp/r5dead_pp.c
$CL --target=wasm32-wasip1 -msimd128 -O3 -DNDEBUG -I$I -dM -E /tmp/r5dead_pp.c | grep -E "define (ITER_UPD|ITER_TH|GATE2|IT2_GOV) "
$CL --target=wasm32-wasip1 -msimd128 -O3 -DNDEBUG -I$I -E /tmp/r5dead_pp.c -o /tmp/r5dead_pp.i
echo "writers of g_dx in preprocessed source: $(grep -cE 'g_dx *= *[^=]' /tmp/r5dead_pp.i)"
echo "save_state/restore_state occurrences: $(grep -cE 'save_state|restore_state' /tmp/r5dead_pp.i)"
grep -nE 'g_dx *= *[^=]' /tmp/r5dead_pp.i | head
