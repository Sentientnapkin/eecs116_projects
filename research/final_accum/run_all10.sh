#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
mk(){ n=$1; shift; python3 mk2.py $n "$F2 $*" r12/f3k.c >> logs/build.log 2>&1; ./ev.sh $n val90; }
mk k5c12 GOV_B=5e6 MAX_CLONES=12 MAX_OBS=12
mk k9c12 GOV_B=9e6 MAX_CLONES=12 MAX_OBS=12
mk k5c10 GOV_B=5e6 MAX_CLONES=10 MAX_OBS=10
mk k5gr GOV_B=5e6 GRID_X=14 GRID_Y=9
mk k9gr GOV_B=9e6 GRID_X=14 GRID_Y=9
mk k9c12o10 GOV_B=9e6 MAX_CLONES=12 MAX_OBS=10
touch logs/step10.done
