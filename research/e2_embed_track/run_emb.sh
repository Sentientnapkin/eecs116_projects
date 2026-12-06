#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/e2_embed_track
export TMPDIR=/tmp OMP_NUM_THREADS=4
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for n in "$@"; do
CUDA_VISIBLE_DEVICES=4 $PY evalv0.py EMB ckpt_$n.pt val90,p0b res/$n cuda:0 > logs/ev_$n.log 2>&1 &
done; wait
