#!/bin/bash
# ev.sh NAME POOL : evaluate builds/NAME/solution.wasm on pool (resumable); evals land in gen3/evals/fa_NAME__POOL.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p1b_boost; PL=${PL:-/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools}; N=$1; P=$2
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
mkdir -p $W/logs; [ -f $W/logs/$N.$P.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py fa_${N} $W/builds/$N/solution.wasm $PL/$P 16 > $W/logs/$N.$P.log 2>&1 && touch $W/logs/$N.$P.done
