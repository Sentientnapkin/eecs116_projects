#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
while [ ! -f logs/step12.done ]; do sleep 30; done
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
for g in 3.2 2.9 2.7 2.4; do n=r2g${g/./}; python3 mk2.py $n "$F2 GOV_B=${g}e6" r12/r2.c >> logs/build.log 2>&1; done
python3 mk2.py r2u25 "$F2 GOV_UMAX=25" r12/r2.c >> logs/build.log 2>&1
for n in r2 r2base r2g32 r2g29 r2g27 r2g24 r2u25; do ./ev.sh $n val90; done
touch logs/step3a.done
