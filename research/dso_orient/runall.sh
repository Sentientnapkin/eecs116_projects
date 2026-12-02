#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/dso_orient
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat $1 | xargs -P 36 -L 1 bash -c '/data/backups/rganapa/Sebastian/venv-teacher/bin/python dso.py $0 $1 1200 ${@:2} >> logs/runall_$1.log 2>&1'
touch done/$2
