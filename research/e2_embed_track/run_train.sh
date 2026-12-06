#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track
export TMPDIR=/tmp OMP_NUM_THREADS=4
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
CUDA_VISIBLE_DEVICES=4 $PY train.py e44 4 4 8000 cuda:0 > logs/train_e44.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 $PY train.py e84 8 4 8000 cuda:0 > logs/train_e84.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 $PY train.py e33 3 3 8000 cuda:0 > logs/train_e33.log 2>&1 &
wait
