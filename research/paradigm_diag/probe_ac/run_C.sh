#!/bin/bash
# Probe C: head trained on the 1116 train flights NOT in train384, ESKF/rollout fine-tune on train384 (head never saw them), eval val90
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_ac
export CUDA_VISIBLE_DEVICES=7
while [ ! -f logs/extra.done ]; do sleep 5; done
[ -f res/H_W200_o384.json ] || $PY train.py --W 200 --nfl 1116 --offset 384 --seed 0 --tag H_W200_o384 --mse_steps 12000 --nll_steps 8000 > logs/H_W200_o384.log 2>&1
$PY C.py --ckpt H_W200_o384 --epochs 10 --tag C_main > logs/C_main.log 2>&1
echo done > logs/C.done
