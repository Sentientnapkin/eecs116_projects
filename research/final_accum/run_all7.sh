#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
for c in "1 1" "2 2" "2 4" "1 3"; do set -- $c; python3 mk2.py s$1$2 "$F2 VVP_DEFER=$1 VVP_DEFER2=$2" r12/f3s.c >> logs/build.log 2>&1; done
for n in s11 s22 s24 s13; do ./ev.sh $n val90; done
touch logs/step7.done
