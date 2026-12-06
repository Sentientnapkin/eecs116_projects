#!/bin/bash
# ev.sh NAME POOLDIR WORKERS  -> evalpool for NAME_r0..2 ; marker logs/ev_NAME_POOLNAME.done
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/f2_planes
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
P=$(basename $2)
cd /data/backups/rganapa/Sebastian/gen3
for r in 0 1 2; do
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py f2_$1_r$r $W/builds/$1_r$r/solution.wasm $2 $3 > $W/logs/ev_$1_r${r}_$P.log 2>&1
done
touch $W/logs/ev_$1_$P.done
