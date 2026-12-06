#!/bin/bash
# waits for GT fetch, trains 250 then 1000 flights (same iters), eval on val90. GPU 7.
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/d4_e2e
P=/data/backups/rganapa/Sebastian/venv-teacher/bin/python; export CUDA_VISIBLE_DEVICES=7 TMPDIR=/tmp
until [ $(ls gt | grep -vc tmp) -ge 252 ]; do sleep 30; done
$P e2e.py --name n250 --flights 250 --iters 8000 > n250.log 2>&1
until [ $(ls gt | grep -vc tmp) -ge 1000 ]; do sleep 30; done
$P e2e.py --name n1000 --flights 1000 --iters 8000 > n1000.log 2>&1
