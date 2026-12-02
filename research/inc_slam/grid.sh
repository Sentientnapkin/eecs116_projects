#!/bin/bash
# grid.sh GRIDNAME "name|defs" ... : build + eval (pool39), 3 parallel x 13 workers; marker logs/GRIDNAME.done
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/inc_slam
G=$1; shift
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/p0b_forest_oracle/pool
i=0
for spec in "$@"; do n=${spec%%|*}; d=${spec#*|}
  ./bld.sh $n "$d" >> logs/build.log 2>&1
  ./ev.sh ${n}_r0 $P 13 &
  i=$((i+1)); if [ $((i%3)) -eq 0 ]; then wait; fi
done; wait; touch logs/$G.done
