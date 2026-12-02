#!/bin/bash
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
B=/data/backups/rganapa/Sebastian/eecs116_projects/research/p0c_base/builds
cd /data/backups/rganapa/Sebastian/gen3
for n in C_g6_r0 C_g7_r0; do /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py fa_p0c_$n $B/$n/solution.wasm pools/val749 24 > $B/../logs/$n.749.log 2>&1; done
touch $B/../logs/conf749.done
