#!/bin/bash
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p2e_aud /data/backups/rganapa/Sebastian/eecs116_projects/research/p2e_grid/builds/aud/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/p0_forensics/pool 16 > /data/backups/rganapa/Sebastian/eecs116_projects/research/p2e_grid/aud.log 2>&1
touch /data/backups/rganapa/Sebastian/eecs116_projects/research/p2e_grid/aud.done
