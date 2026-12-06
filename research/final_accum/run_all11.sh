#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
for g in 5 9; do for k in 1 2; do p=$([ $k = 1 ] && echo 0.606 || echo 0.594)
 sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD $p/" r12/f3s.c > g${g}_r$k.c; python3 mk2.py g${g}_r$k "$F2 GOV_B=${g}e6" g${g}_r$k.c >> logs/build.log 2>&1; ./ev.sh g${g}_r$k val90; done; done
for g in 4 6; do python3 mk2.py g$g "$F2 GOV_B=${g}e6" r12/f3s.c >> logs/build.log 2>&1; ./ev.sh g$g val90; done
./ev.sh g5 v3val; ./ev.sh g9 v3val; ./ev.sh s11 v3val
touch logs/step11.done
