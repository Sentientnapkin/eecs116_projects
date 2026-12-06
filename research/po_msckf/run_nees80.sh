#!/bin/bash
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
for n in z0td o1td o2td; do /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py po_$n $P/builds/${n}_r0/solution.wasm $P/pool35 10 > $P/logs/nees80_$n.log 2>&1; done
touch $P/logs/nees80.done
