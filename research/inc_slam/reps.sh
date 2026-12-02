#!/bin/bash
# reps.sh NAME "DEFS" [POOLDIR] [WK]: builds r0,r1,r2 (PIXEL_STD reps) and evaluates them (resumable); marker logs/reps_NAME.done
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/inc_slam
N=$1; P=${3:-/data/backups/rganapa/Sebastian/eecs116_projects/research/p0b_forest_oracle/pool}
REPS="0 1 2" ./bld.sh $N "$2" >> logs/build.log 2>&1
for k in 0 1 2; do ./ev.sh ${N}_r$k $P ${4:-13} & done
wait
touch logs/reps_$N.done
