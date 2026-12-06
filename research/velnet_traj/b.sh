#!/bin/bash
# b.sh NAME "extra flags" [src]
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
python3 mk2.py $1 "$F2 $2" ${3:-base.c} >> logs/build.log 2>&1; tail -1 logs/build.log
