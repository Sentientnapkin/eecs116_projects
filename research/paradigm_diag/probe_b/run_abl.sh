#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/probe_b
export TMPDIR=/tmp CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=3 HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for m in nogrv nowin; do [ -f runs/abl500_$m/result.json ] || $PY -B lvb.py --tag abl500_$m --list lists/train500.txt --epochs 80 --mask $m --only_imu 1 > logs/abl500_$m.log 2>&1; done
