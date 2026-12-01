#!/bin/bash
# ev.sh NAME POOL : evaluate builds/NAME/solution.wasm on pools/POOL (resumable)
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/adaptive_trust; N=$1; P=$2
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/logs/$N.$P.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py at_${N} $W/builds/$N/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/$P 8 > $W/logs/$N.$P.log 2>&1 && touch $W/logs/$N.$P.done
