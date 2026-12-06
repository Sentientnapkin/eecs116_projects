#!/bin/bash
# runs all flights, 5 parallel on GPU 3
M=/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro; C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate; . $C/ext/env.sh
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$C/ext/dpvo TMPDIR=/tmp OMP_NUM_THREADS=2
ls $M/pool61 | sed 's/.zip//' | xargs -P 5 -I{} sh -c "python $M/run_dpvo_win.py {} > $M/dpvo_win/{}.log 2>&1"
touch $M/dpvo_win/ALL.done
