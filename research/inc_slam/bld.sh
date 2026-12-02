#!/bin/bash
# bld.sh NAME "EXTRA DEFS" [SRC]: builds builds/NAME_r{0,1,2} (PIXEL_STD 0.6/0.606/0.594) from src/inc.c (default) with the cal40 flags
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/inc_slam
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=${GOVB:-4e6} TA_MODE=3 P1A_CAL=1"
p=(0.6 0.606 0.594)
for k in ${REPS:-0}; do n=$1_r$k; mkdir -p srcs
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" ${3:-src/inc.c} > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$F2 $2" srcs/$n.c 2>&1 | tail -3
done
