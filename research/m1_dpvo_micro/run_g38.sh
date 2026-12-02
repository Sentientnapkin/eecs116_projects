#!/bin/bash
# run_g38.sh REP : g38d100_rREP on pool61 -> g38/rREP
R=/data/backups/rganapa/Sebastian/eecs116_projects/research
M=$R/m1_dpvo_micro; export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py m1_g38_r$1 $R/server_twin/builds/g38d100_r$1/solution.wasm $M/pool61 8 > $M/g38/r$1.log 2>&1 && touch $M/g38/r$1.done
