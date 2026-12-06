#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
R=$PWD
cd /data/backups/rganapa/Sebastian/gen3
for p in pool_hi pool_ctl; do
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py rf_dump_$p $R/builds/dump/solution.wasm $R/$p 34 > $R/logs/dump_$p.log 2>&1
done
touch $R/logs/dump.done
