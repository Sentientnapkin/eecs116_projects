#!/bin/bash
# ev.sh NAME : evaluate builds/NAME/solution.wasm on val90 (resumable); result gen3/evals/fa_NAME__val90.json  (POOL env overrides)
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes; N=$1; P=${POOL:-val90}
PL=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools; [ -d /data/backups/rganapa/Sebastian/gen3/pools/$P ] && PL=/data/backups/rganapa/Sebastian/gen3/pools
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
mkdir -p $W/logs; [ -f $W/logs/$N.$P.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py fa_${N} $W/builds/$N/solution.wasm $PL/$P ${WK:-24} > $W/logs/$N.$P.log 2>&1 && touch $W/logs/$N.$P.done
