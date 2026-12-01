#!/bin/bash
# runb.sh SRC "name|defs" ... : build + val90 eval each (sequential, resumable)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1b
SRC=$1; shift
for spec in "$@"; do
  n=${spec%%|*}; d=${spec#*|}
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "LV_PERIOD=0 $d" $SRC >> logs/build.log 2>&1
  ./ev.sh $n val90
done
touch logs/batch_$$.done
