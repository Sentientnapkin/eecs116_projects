#!/bin/bash
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py po_m0obs $P/builds/m0_r0/solution.wasm $P/pool91 30 > $P/logs/m0.log 2>&1
touch $P/logs/m0.done
