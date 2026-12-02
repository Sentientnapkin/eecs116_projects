#!/bin/bash
# bld.sh NAME SRC "EXTRA DEFS" -> builds/NAME/solution.wasm (base g38d100 flags + extras)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super
B="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100"
[ -f builds/$1/solution.wasm ] && exit 0
python3 mk.py $1 "$B $3" $2 | tail -1
