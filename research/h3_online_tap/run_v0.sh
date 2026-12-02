#!/bin/bash
# run_v0.sh GPU tracker...   (all strictly causal; sets=all)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h3_online_tap
export TMPDIR=/tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf NA=14 NS=40 ASTRIDE=40
g=$1; shift
for t in "$@"; do CUDA_VISIBLE_DEVICES=$g ./venv/bin/python bench.py $t all res/$t cuda:0 > logs/$t.log 2>&1; done
touch logs/v0_gpu$g.done
