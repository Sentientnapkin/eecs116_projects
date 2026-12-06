#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage
while [ ! -f logs/stage3.done ]; do sleep 20; done
rep(){ for k in 0 1 2; do p=(0.6 0.606 0.594); n=$1_r$k
    sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" $3 > src_$n.c
    [ -f builds/$n/solution.wasm ] || python3 mk2.py $n "$2" src_$n.c >> logs/build.log 2>&1; ./ev.sh $n val90; done; }
rep r6ref "GOV_B=7e6" r6ref.c
rep r6ta_m3 "TA_MODE=3 GOV_B=7e6" r6ta.c
rep r6ta_m2 "TA_MODE=2 GOV_B=7e6" r6ta.c
touch logs/stage4.done
