#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track
export TMPDIR=/tmp OMP_NUM_THREADS=1
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for s in val90 p0b train; do mkdir -p /data/backups/rganapa/Sebastian/tmp/e2cache/$s
 $PY prep.py $s | xargs -P 24 -L1 $PY prep.py one > logs/prep_$s.log 2>&1; done; touch logs/prep.done
