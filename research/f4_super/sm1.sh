#!/bin/bash
# sm1.sh EP TAG [M] [PRIOR]
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f4_super
E=/data/backups/rganapa/Sebastian/gen3/evals/f4_logv90/val90/f4_logv90-8a5f4dbb
export PYTHONPATH=/data/backups/rganapa/Sebastian/tmp/f4pkgs OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/data/backups/rganapa/Sebastian/venv-teacher/bin/python smoother.py ../final_accum/pools/val90/$1.zip $E/$1/report res/sm_$2_$1.json ${3:-8} ${4:-1} ${5:-0} > logs/sm_$2_$1.log 2>&1
