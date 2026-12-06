#!/bin/bash
# run1.sh NAME "FLAGS" [SRC=src_or.c] : build + eval on val90 (resumable); res/NAME.json (per-flight ATE), res/NAME.fuel.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1; N=$1; FL=$2; SRC=${3:-src_or.c}
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/res/$N.json ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd $W
[ -f builds/$N/solution.wasm ] || python3 mk3.py $N "$FL" $W/$SRC >> logs/build.log 2>&1 || { echo BUILD FAIL $N; exit 1; }
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p1_${N} $W/builds/$N/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90 8 > $W/logs/$N.log 2>&1
cp /data/backups/rganapa/Sebastian/gen3/evals/p1_${N}__val90.json $W/res/$N.json
/data/backups/rganapa/Sebastian/venv-teacher/bin/python $W/harvest.py $N
rm -f /data/backups/rganapa/Sebastian/gen3/evals/p1_${N}__val90.json
echo "$FL" > $W/builds/$N/flags.txt
