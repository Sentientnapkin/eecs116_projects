#!/bin/bash
# bld.sh NAME SRC "DEFS"  -> builds/NAME_r{0,1,2}
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f2_planes
p=(0.6 0.606 0.594)
FL="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100"
for k in 0 1 2; do n=$1_r$k; mkdir -p srcs
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" $2 > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$FL $3" srcs/$n.c | tail -1
done
