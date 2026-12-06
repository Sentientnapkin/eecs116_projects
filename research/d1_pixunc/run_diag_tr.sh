#!/bin/bash
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py d1diag_tp96 $W/builds/diag2/solution.wasm $W/tp96 8 > $W/logs/diag.tp96.log 2>&1 && touch $W/logs/diag.tp96.done
cd $W && ./bd.sh tp96 /data/backups/rganapa/Sebastian/gen3/evals/d1diag_tp96/tp96 data/tp96 && touch logs/bd.tp96.done
