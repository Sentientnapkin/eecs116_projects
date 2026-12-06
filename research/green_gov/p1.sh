#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/green_gov
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
for k in 0 1 2; do p=(0.6 0.606 0.594); sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" src/base.c > src/gr_r$k.c
 [ -f builds/gr_r$k/solution.wasm ] || python3 mk2.py gr_r$k "$F2 GOV_B=5e6 GREEN=1" src/gr_r$k.c >> logs/build.log 2>&1
 ./ev.sh gr_r$k val90; done
touch logs/p1.done
