#!/bin/bash
# mk_r10.sh OUT.wasm "R10 -D flags" : HF snace_vsc_fc2.c -> mk_tav.py (P1A_CAL governor) -> mk_r10.py (gated switches) -> wasm
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r10-realgate
cd $H
python3 mk_tav.py hf/snace_vsc_fc2.c src/tav.c
python3 mk_r10.py src/tav.c src/r10.c
bash mk_base.sh $H/src/r10.c "$1" "$2"
