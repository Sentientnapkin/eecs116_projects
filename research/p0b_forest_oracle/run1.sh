#!/bin/bash
# run1.sh NAME "EXTRA DEFS" : build fc2-g7 + oracle harness, eval on pool (13 worst val749 forest + val90 forest), resumable. res/NAME.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p0b_forest_oracle; N=$1; FL="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=7e6 TA_MODE=3 $2"
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/res/$N.json ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd $W
[ -f builds/$N/solution.wasm ] || python3 mk3.py $N "$FL" $W/src_or.c >> logs/build.log 2>&1 || { echo BUILD FAIL $N; exit 1; }
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p0b_${N} $W/builds/$N/solution.wasm $W/pool 8 > $W/logs/$N.log 2>&1
cp /data/backups/rganapa/Sebastian/gen3/evals/p0b_${N}__pool.json $W/res/$N.json
grep -h "^ORS" -r /data/backups/rganapa/Sebastian/gen3/evals/p0b_${N}/pool 2>/dev/null | tail -n 3 > $W/res/$N.ors
rm -rf /data/backups/rganapa/Sebastian/gen3/evals/p0b_${N}__pool.json /data/backups/rganapa/Sebastian/gen3/evals/p0b_${N}
echo "$2" > $W/builds/$N/extra.txt
