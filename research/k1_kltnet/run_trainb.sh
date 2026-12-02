#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/k1_kltnet
export TMPDIR=/tmp OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=5
/data/backups/rganapa/Sebastian/venv-teacher/bin/python train_b.py 2 refb 24000 cuda:0 ckpt_flow.pt > logs/train_refb.log 2>&1
touch logs/trainb.done
