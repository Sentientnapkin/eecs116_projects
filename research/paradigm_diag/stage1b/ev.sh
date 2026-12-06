#!/bin/bash
# ev.sh NAME POOL : evaluate stage1b/builds/NAME/solution.wasm on final_accum/pools/POOL (resumable); results gen3/evals/pd1b_NAME__POOL.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1b; N=$1; P=$2
POOLS=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools
[ -d $W/pools/$2 ] && POOLS=$W/pools
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/logs/$N.$P.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py pd1b_${N} $W/builds/$N/solution.wasm $POOLS/$P 8 > $W/logs/$N.$P.log 2>&1 && touch $W/logs/$N.$P.done
