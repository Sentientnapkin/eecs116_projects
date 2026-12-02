#!/bin/bash
# run_eval.sh TAG REFCK FLOWCK : base + k1 thr sweep on 4 split groups
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/k1_kltnet
export TMPDIR=/tmp OMP_NUM_THREADS=2
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
TAG=$1; export REFCK=$2 FLOWCK=$3
for g in "main:val90,p0b" "twin:twin" "ro:val90ro"; do n=${g%%:*}; sp=${g#*:}
 [ -f res/base_$n.done ] || CUDA_VISIBLE_DEVICES=7 $PY evalk.py base $sp res/base_$n cuda:0 > logs/ev_base_$n.log 2>&1
 for thr in 0.3 0.5 0.7; do CUDA_VISIBLE_DEVICES=7 THR=$thr $PY evalk.py k1 $sp res/${TAG}_t${thr}_$n cuda:0 > logs/ev_${TAG}_${thr}_$n.log 2>&1; done
done; touch logs/eval_$TAG.done
