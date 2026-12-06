#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track
export TMPDIR=/tmp OMP_NUM_THREADS=4
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
CUDA_VISIBLE_DEVICES=4 TAU=0.05 $PY train.py d16 116 8 12000 cuda:0 > logs/train_d16.log 2>&1
CUDA_VISIBLE_DEVICES=4 $PY evalv0.py EMB ckpt_d16.pt val90,p0b res/d16 cuda:0 > logs/ev_d16.log 2>&1
