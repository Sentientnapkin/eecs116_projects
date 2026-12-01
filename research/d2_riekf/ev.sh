#!/bin/bash
# ev.sh NAME POOL : evaluate d2_riekf/builds/NAME/solution.wasm on POOL (val90 = final_accum/pools/val90; sub12 = stage1b/pools/sub12); results gen3/evals/d2_NAME__POOL.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/d2_riekf; N=$1; P=$2
POOLS=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools
[ -d /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1b/pools/$2 ] && POOLS=/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1b/pools
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/logs/$N.$P.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py d2_${N} $W/builds/$N/solution.wasm $POOLS/$P 8 > $W/logs/$N.$P.log 2>&1 && touch $W/logs/$N.$P.done
