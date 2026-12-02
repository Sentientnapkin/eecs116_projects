#!/bin/bash
# bld.sh NAME "EXTRA DEFS" [PIXEL_STD-rep list]: builds NAME_r0/_r1/_r2 (PIXEL_STD 0.6/0.606/0.594) from var.c
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=${GOVB:-7e6} TA_MODE=3"
p=(0.6 0.606 0.594)
for k in 0 1 2; do n=$1_r$k; mkdir -p srcs
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" ${SRC:-var.c} > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$F2 $2" srcs/$n.c | tail -1
done
