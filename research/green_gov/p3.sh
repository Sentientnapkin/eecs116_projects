#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/green_gov
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=5e6"
declare -A V=( [pr]="PRIO=1" [nr]="NS_RESERVE=300e3" [rb]="RBONUS=500000" [prrb]="PRIO=1 RBONUS=500000" )
for v in rb prrb; do
 for k in 0 1 2; do p=(0.6 0.606 0.594); sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" src/fx.c > src/${v}_r$k.c
  [ -f builds/${v}_r$k/solution.wasm ] || python3 mk2.py ${v}_r$k "$F2 ${V[$v]}" src/${v}_r$k.c >> logs/build.log 2>&1
  ./ev.sh ${v}_r$k val90; done; done
touch logs/p3.done
