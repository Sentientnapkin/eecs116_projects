#!/usr/bin/env bash
set -euo pipefail
cd /data/backups/rganapa/Sebastian/eecs116_projects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
bash research/stage2_depth_feature_eval/msckf_e1/build_actual.sh > research/stage2_depth_feature_eval/msckf_e1/build.log 2>&1
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B research/stage2_depth_feature_eval/msckf_e1/run_actual.py
