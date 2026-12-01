#!/bin/bash
# mkfinal.sh DEFS OUT.wasm : regenerate r7.c from r6x.c (patch_r7.py), build with mk6.sh (r5kc config + -mllvm flags), viobench check, sha256
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
cd $H
python3 r7tools/patch_r7.py r6x.c /tmp/r7_regen.c > /dev/null; cmp /tmp/r7_regen.c r7.c
D=""; for d in $1; do D="$D -D$d"; done
WS=${WS:-ws_r7final} bash mk6.sh r7.c "$2" "$D" > /dev/null
source ~/.venv/bin/activate; viobench check "$2" | tail -1; sha256sum "$2"
