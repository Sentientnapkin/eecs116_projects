#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=/data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
# usage: run2.sh name... ; evaluates builds/NAME_rK on val749 (resumable)
for n in "$@"; do for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.v749.done ] && continue
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm /data/backups/rganapa/Sebastian/gen3/pools/val749 36 > $S/logs/$m.v749.log 2>&1) && touch logs/$m.v749.done
done; done; touch logs/run2.$1.done
