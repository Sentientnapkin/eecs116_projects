#!/bin/bash
# mk_base.sh SRC.c OUT.wasm [EXTRA -D flags]: build with the g38d100 flags (research/f4_super/bld.sh on origin/research/stage3-dec01)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r10-realgate
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
D="-DP1A_CAL=1 -DVVP_DEFER=0 -DTA_MODE=0 -DGOV_B=3.8e6 -DDETECT_MIN_SCORE=100"
bash $H/bld.sh "$1" "$2" "$D $3" "$F2"
