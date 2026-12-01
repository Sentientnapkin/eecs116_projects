#!/bin/bash
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac
export CUDA_VISIBLE_DEVICES=7
while [ ! -f logs/C.done ]; do sleep 5; done
$PY train.py --W 200 --nfl 1500 --width 64 --seed 0 --tag A_W200_n1500_w64 --mse_steps 12000 --nll_steps 8000 > logs/A_W200_n1500_w64.log 2>&1
$PY corr.py A_W200_n1500_w64 > /dev/null
echo done > logs/small.done
