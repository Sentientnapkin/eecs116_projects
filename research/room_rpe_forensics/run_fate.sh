#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py rf_fate /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics/builds/fate/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics/pool_fate 9 > /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics/logs/fate.log 2>&1
touch /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics/logs/fate.done
