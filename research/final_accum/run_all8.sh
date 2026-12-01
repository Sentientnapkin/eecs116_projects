#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
for g in 3.5 3.4 3.3; do python3 mk2.py s11g${g/./} "$F2 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=${g}e6" r12/f3s.c >> logs/build.log 2>&1; done
for k in 1 2; do p=$([ $k = 1 ] && echo 0.606 || echo 0.594); sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD $p/" r12/f3s.c > s11_r$k.c; grep -q "PIXEL_STD $p" s11_r$k.c || exit 1
 python3 mk2.py s11_r$k "$F2 VVP_DEFER=1 VVP_DEFER2=1" s11_r$k.c >> logs/build.log 2>&1; done
for n in s11g35 s11g34 s11g33 s11_r1 s11_r2; do ./ev.sh $n val90; done
./ev.sh s11 v3val
touch logs/step8.done
