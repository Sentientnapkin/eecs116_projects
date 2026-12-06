#!/bin/bash
# DIAG=2 (+TR lines) closed loop on val90
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py d1diag_val90 $W/builds/diag2/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90 8 > $W/logs/diag.val90.log 2>&1 && touch $W/logs/diag.val90.done
