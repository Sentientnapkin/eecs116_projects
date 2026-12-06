#!/bin/bash
# Further tests: g9+TA replicates, KREF2 replicates at g7 and g9, then val749 for g7+TA vs g9+TA.
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage
P=../../../venv-teacher/bin/python; G=/data/backups/rganapa/Sebastian/gen3; V=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 TA_MODE=3"
export TMPDIR=/tmp
b() { [ -f builds/$1/solution.wasm ] || $P mk2.py $1 "$2" /tmp/ta_src.c >/dev/null 2>&1; }
e() { (cd $G && ../venv-teacher/bin/python -B evalpool.py fa_$1 /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage/builds/$1/solution.wasm $2 40 > /tmp/more_$1_$(basename $2).log 2>&1); }
b tg9_r1 "$F GOV_B=9e6 PIXEL_STD=0.606" & b tg9_r2 "$F GOV_B=9e6 PIXEL_STD=0.594" & b k2g7_r1 "$F GOV_B=7e6 TA_KREF=2.0 PIXEL_STD=0.606" & b k2g7_r2 "$F GOV_B=7e6 TA_KREF=2.0 PIXEL_STD=0.594" & b k2g9 "$F GOV_B=9e6 TA_KREF=2.0" & wait
for n in tg9_r1 tg9_r2 k2g7_r1 k2g7_r2 k2g9; do e $n $V & done; wait
echo stage1 > more.stage
for n in ta_g7_m3_r0 tg9; do e $n $G/pools/val749; done
echo stage2 > more.stage; touch more.done
