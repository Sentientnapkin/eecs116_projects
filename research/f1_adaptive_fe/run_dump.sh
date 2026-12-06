#!/bin/bash
R=/data/backups/rganapa/Sebastian/eecs116_projects/research/f1_adaptive_fe
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
for n in f1d_d1000 f1d_d100; do
 /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py $n $R/builds/$n/solution.wasm /data/backups/rganapa/Sebastian/gen3/pools/val749 15 > $R/logs/$n.log 2>&1 &
done
wait; touch $R/logs/dump.done
