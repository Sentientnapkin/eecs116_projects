#!/bin/bash
# stage 1: build + single-rep screening on val90 (g5 base, PIXEL_STD 0.6)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
mkdir -p logs
for m in 3 2 1; do python3 mk2.py ta_g5_m$m "$F2 GOV_B=5e6 TA_MODE=$m" ta.c >> logs/build.log 2>&1; ./ev.sh ta_g5_m$m val90; done
touch logs/stage1.done
