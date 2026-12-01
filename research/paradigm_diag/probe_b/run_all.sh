#!/bin/bash
# Probe B: A2 +/- IMU branch at 100/500/2000 flights (GPU 5 only)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_b
export TMPDIR=/tmp CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=3 HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for cfg in "100 40" "500 80" "2000 120"; do set -- $cfg
  [ -f runs/n$1/result.json ] || $PY -B lvb.py --tag n$1 --list lists/train$1.txt --epochs $2 > logs/n$1.log 2>&1
done
