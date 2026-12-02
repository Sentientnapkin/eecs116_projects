#!/bin/bash
# pe.sh NAME : eval builds/NAME on forest pool (39), result res/NAME.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p4_infpt; N=$1
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
mkdir -p $W/res; [ -f $W/res/$N.json ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p4_${N} $W/builds/$N/solution.wasm $W/../p0b_forest_oracle/pool 8 > $W/logs/$N.pool.log 2>&1
cp evals/p4_${N}__pool.json $W/res/$N.json && rm -rf evals/p4_${N}__pool.json evals/p4_${N}
