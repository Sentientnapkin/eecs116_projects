#!/bin/bash
# stage 2: fine-tune imuf3 through the differentiable ESKF (estimated attitude), 10 s / 20 s windows, GPU 7
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj
export CUDA_VISIBLE_DEVICES=7 TMPDIR=/tmp OMP_NUM_THREADS=3
P=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$P -B ft.py --tag s2a --init runs/s1/imuf3_best.pt --cfg 'imuf3:imu=1;f3=1' --steps 3000 --lam 0.3 --per 5 --pscale 1.0 --nflights 3000 > logs/s2a.log 2>&1
