#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag
export TMPDIR=/tmp CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=3
P=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
for k in 0 1 2 3 4 5 6 7; do $P -B gen_pred.py A $k/8 > logs/predA$k.log 2>&1 & done; wait
$P -B gen_pred.py B a3,a2,ft > logs/predB.log 2>&1
touch logs/pred.done
