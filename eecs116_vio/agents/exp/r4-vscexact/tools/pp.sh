#!/bin/bash
# pp.sh SRC.c OUT.txt : active-line view of SRC.c under the preserved_best flags
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r4-vscexact
CL=$HOME/ws_r4vsc/build/toolchain/wasi-sdk/bin/clang
DEFS=""
cp "$1" /tmp/r4vsc_solution.c
$CL --target=wasm32-wasip1 -msimd128 -O3 -DNDEBUG -I$HOME/ws_r4vsc/runtime/native $(for d in $DEFS; do printf -- '-D%s ' "$d"; done) -E /tmp/r4vsc_solution.c -o /tmp/r4vsc.i
python3 $H/tools/active.py "$1" /tmp/r4vsc.i "$2"
