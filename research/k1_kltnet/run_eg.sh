#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/k1_kltnet
export TMPDIR=/tmp OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=7 EGATE=6 REFCK=ckpt_ref.pt FLOWCK=ckpt_flow.pt THR=0.5
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$PY evalk.py base twin res/eg6_base_twin cuda:0 > logs/eg1.log 2>&1
$PY evalk.py k1 twin res/eg6_k1_twin cuda:0 > logs/eg2.log 2>&1
MAXF=25 $PY evalk.py base val90 res/eg6_base_m25 cuda:0 > logs/eg3.log 2>&1
MAXF=25 $PY evalk.py k1 val90 res/eg6_k1_m25 cuda:0 > logs/eg4.log 2>&1
touch logs/eg.done
