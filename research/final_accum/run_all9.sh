#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
for g in 5 7 9 12; do python3 mk2.py g$g "$F2 GOV_B=${g}e6" r12/f3s.c >> logs/build.log 2>&1; done
for g in 7 5 9 12; do ./ev.sh g$g val90; done
touch logs/step9.done
