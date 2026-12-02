#!/bin/bash
# bld.sh NAME SRC "DEFS" -> NAME_r0..2 (PIXEL_STD reps) under l2_direct_reloc/builds
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/l2_direct_reloc
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=4.0e6 TA_MODE=3 P1A_CAL=1"
p=(0.6 0.606 0.594); mkdir -p srcs
for k in 0 1 2; do n=$1_r$k
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" $2 > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || /data/backups/rganapa/Sebastian/venv-teacher/bin/python mk.py $n "$F2 $3" srcs/$n.c | tail -1
done
