#!/bin/bash
# builds NAME in {ctl,t08,t12} x rep {0,1,2}; PIXEL_STD per rep (0.6,0.606,0.594) as the r2_trackage replicates
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2b_rotation
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=7e6 TA_MODE=3"
p=(0.6 0.606 0.594)
for k in 0 1 2; do
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" p2b.c > src_r$k.c
  for v in "ctl:" "t08:P2B_ON=1 P2B_THR=0.08" "t12:P2B_ON=1 P2B_THR=0.12"; do n=${v%%:*}_r$k; d=${v#*:}
    [ -f builds/$n/solution.wasm ] || python3 mk2.py $n "$F $d" src_r$k.c
  done
done
