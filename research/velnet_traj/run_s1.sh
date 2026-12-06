#!/bin/bash
# stage 1: per-window NLL, A2-size arms in lockstep on 9,429 non-twin flights (+15% old data), GPU 7
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj
export CUDA_VISIBLE_DEVICES=7 TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf OMP_NUM_THREADS=3
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B lvt.py --tag s1 --cfgs 'base:imu=0|imu:imu=1|imuf3:imu=1;f3=1|f3:f3=1' --epochs 200 > logs/s1.log 2>&1
