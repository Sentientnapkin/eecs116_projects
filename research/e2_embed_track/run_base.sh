#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track
export TMPDIR=/tmp OMP_NUM_THREADS=4
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
CUDA_VISIBLE_DEVICES=6 $PY evalv0.py I320 x val90,p0b res/I320 cuda:0 > logs/ev_I320.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 $PY evalv0.py I160 x val90,p0b res/I160 cuda:0 > logs/ev_I160.log 2>&1 &
wait
