#!/bin/bash
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py po_s0dump $P/builds/td1_r0/solution.wasm $P/pool35 8 > $P/logs/s0dump.log 2>&1
touch $P/logs/s0dump.done
