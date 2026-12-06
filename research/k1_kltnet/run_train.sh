#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/k1_kltnet
export TMPDIR=/tmp OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=5
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$PY train.py 1 flow 4000 cuda:0 > logs/train_flow.log 2>&1
$PY train.py 2 ref 12000 cuda:0 ckpt_flow.pt > logs/train_ref.log 2>&1
touch logs/train.done
