#!/bin/bash
# syms.sh : non-static (global) symbols defined by each variant source (they would clash when bundled)
T=$HOME/ws_r12/build/toolchain/wasi-sdk/bin
P=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp
cd /tmp
for s in r10-realgate/src/tav.c r12-dispatch/src/tav_s1.c r12-dispatch/ref/gslv_s3ft2.c r6-ate/r6.c r12-dispatch/src/ta.c r12-dispatch/src/snace_vsc.c r12-dispatch/ref/snace_vsc_fc2.c r10-realgate/src/r10.c; do
  $T/clang --target=wasm32-wasip1 -O1 -msimd128 -I $HOME/ws_r12/runtime/native -c $P/$s -o x.o 2>/dev/null
  g=$($T/llvm-nm --defined-only x.o | awk '$2 ~ /[A-Z]/ {print $3}' | tr '\n' ' ')
  echo "== $s: $g"
done
