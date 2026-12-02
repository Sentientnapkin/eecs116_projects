#!/bin/bash
# mk.sh TAG "DEFS" : builds TAG_r{0,1,2} (PIXEL_STD 0.6/0.606/0.594) from p2d.c
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2d_marg
BASEF="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=7e6 TA_MODE=3"
p=(0.6 0.606 0.594)
for k in 0 1 2; do n=$1_r$k
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" p2d.c > src_$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk2.py $n "$BASEF $2" src_$n.c >> build.log 2>&1
  sha256sum builds/$n/solution.wasm | cut -c1-16 >> shas.txt
done
