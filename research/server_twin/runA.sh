#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=$PWD; W=/data/backups/rganapa/Sebastian/gen3/pools
cd /data/backups/rganapa/Sebastian/gen3
for p in $W/val749 $S/pools/server_twin_120; do n=$(basename $p); [ -f $S/logs/A_$n.done ] && continue
 ../venv-teacher/bin/python -B evalpool.py st_fc2nodef_r0 $S/builds/fc2nodef_r0/solution.wasm $p 60 > $S/logs/A_$n.log 2>&1 && touch $S/logs/A_$n.done; done
touch $S/logs/runA.done
