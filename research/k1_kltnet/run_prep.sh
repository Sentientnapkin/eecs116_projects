#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/k1_kltnet
export TMPDIR=/tmp OMP_NUM_THREADS=1
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for s in twin val90 p0b train val90ro; do mkdir -p /data/backups/rganapa/Sebastian/tmp/k1cache/$s
 $PY prep.py $s | xargs -P 10 -L1 $PY prep.py one > logs/prep_$s.log 2>&1; done; touch logs/prep.done
