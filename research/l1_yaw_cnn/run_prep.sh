#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/l1_yaw_cnn
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for s in val90 train p0b; do mkdir -p /data/backups/rganapa/Sebastian/tmp/l1cache/$s
 $PY prep.py $s 0 | xargs -P 28 -L1 $PY prep.py one > logs/prep_$s.log 2>&1; touch /data/backups/rganapa/Sebastian/tmp/l1cache/$s/DONE; done; touch logs/prep.done
