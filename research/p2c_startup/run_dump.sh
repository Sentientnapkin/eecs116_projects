#!/bin/bash
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p2c_dump /data/backups/rganapa/Sebastian/eecs116_projects/research/p0_forensics/build_dump/solution.wasm pools/val749 16 > /data/backups/rganapa/Sebastian/eecs116_projects/research/p2c_startup/dump.log 2>&1
touch /data/backups/rganapa/Sebastian/eecs116_projects/research/p2c_startup/dump.done
