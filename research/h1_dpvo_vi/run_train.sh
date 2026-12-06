#!/bin/bash
# run_train.sh GPU NAME args...
H=/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi; C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate; . $C/ext/env.sh
export PYTHONPATH=$C/ext/dpvo CUDA_VISIBLE_DEVICES=$1 TMPDIR=/tmp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; shift
cd $H; python train.py "$@" > logs/trainout_$1.log 2>&1
