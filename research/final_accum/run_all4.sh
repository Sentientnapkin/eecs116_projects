#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
python3 mk2.py e3 "$F2 VVP_DEFER=3" r12/s1e.c >> logs/build.log 2>&1
for g in 3.2 2.9 2.7 2.4; do python3 mk2.py e3g${g/./} "$F2 VVP_DEFER=3 GOV_B=${g}e6" r12/s1e.c >> logs/build.log 2>&1; done
for n in e3 e3g32 e3g29 e3g27 e3g24; do ./ev.sh $n val90; done
touch logs/step4.done
