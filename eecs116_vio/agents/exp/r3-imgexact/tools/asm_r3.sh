#!/bin/bash
# asm.sh SRC.c OUT.s : wasm assembly of SRC.c with the build's flags
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r3-imgexact
CL=$HOME/ws_r3ie/build/toolchain/wasi-sdk/bin/clang
DEFS=$(tr -d '\r' < $H/src/flags.txt)
cp "$1" /tmp/r3ie_asm.c
$CL --target=wasm32-wasip1 -O3 -DNDEBUG -O2 -msimd128 -I$HOME/ws_r3ie/runtime/native $(for d in $DEFS; do printf -- '-D%s ' "$d"; done) -O3 $3 -S /tmp/r3ie_asm.c -o "$2" 2>/dev/null
