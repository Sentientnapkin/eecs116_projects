#!/bin/bash
# causal IMU window (ends at frame b): offsets -4..+1 ; imu net only (noimu results reused from run_all.sh)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_b
export TMPDIR=/tmp CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=3 HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for cfg in "500 80" "2000 120"; do set -- $cfg
  [ -f runs/c$1/result.json ] || $PY -B lvb.py --tag c$1 --list lists/train$1.txt --epochs $2 --offs=-4,-3,-2,-1,0,1 --only_imu 1 > logs/c$1.log 2>&1
done
