#!/bin/bash
# ev.sh NAME [POOLDIR] [WORKERS]: eval builds/NAME/solution.wasm on POOLDIR (default Forest pool39), keeps trajectories; res/NAME.<pooltag>.json ; done marker logs/NAME.<tag>.done
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/inc_slam; N=$1; PD=${2:-/data/backups/rganapa/Sebastian/eecs116_projects/research/p0b_forest_oracle/pool}; WK=${3:-10}; TAG=$(basename $PD)
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/logs/$N.$TAG.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py inc_${N} $W/builds/$N/solution.wasm $PD $WK > $W/logs/$N.$TAG.log 2>&1 && cp evals/inc_${N}__$TAG.json $W/res/$N.$TAG.json && touch $W/logs/$N.$TAG.done
