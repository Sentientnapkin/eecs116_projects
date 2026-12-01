#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage
P=../../../venv-teacher/bin/python; G=/data/backups/rganapa/Sebastian/gen3; V=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90; B=$PWD/builds
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 TA_MODE=3"
export TMPDIR=/tmp
S1=builds/ta_g7_m3_r1/src/solution.c; S2=builds/ta_g7_m3_r2/src/solution.c
cp $S1 /tmp/ta_s1.c; cp $S2 /tmp/ta_s2.c
$P mk2.py tg9_r1 "$F GOV_B=9e6" /tmp/ta_s1.c >/dev/null 2>&1 & $P mk2.py tg9_r2 "$F GOV_B=9e6" /tmp/ta_s2.c >/dev/null 2>&1 &
$P mk2.py k2g7_r1 "$F GOV_B=7e6 TA_KREF=2.0" /tmp/ta_s1.c >/dev/null 2>&1 & $P mk2.py k2g7_r2 "$F GOV_B=7e6 TA_KREF=2.0" /tmp/ta_s2.c >/dev/null 2>&1 & wait
sha256sum builds/tg9*/solution.wasm builds/k2g7*/solution.wasm builds/v2/solution.wasm > shas.txt
for n in tg9_r1 tg9_r2 k2g7_r1 k2g7_r2; do (cd $G && ../venv-teacher/bin/python -B evalpool.py fa_$n $B/$n/solution.wasm $V 40 > /tmp/m2_$n.log 2>&1) & done; wait
echo stage1 > more2.stage
for n in ta_g7_m3_r0 tg9; do (cd $G && ../venv-teacher/bin/python -B evalpool.py fa_$n $B/$n/solution.wasm $G/pools/val749 40 > /tmp/m2_${n}_749.log 2>&1); done
echo stage2 > more2.stage
