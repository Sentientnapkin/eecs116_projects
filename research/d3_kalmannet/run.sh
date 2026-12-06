#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/d3_kalmannet
export CUDA_VISIBLE_DEVICES=6
for s in 0 1 2; do /data/backups/rganapa/Sebastian/venv-teacher/bin/python gm.py --seed $s --tag s$s --it0 400 --it1 1500 > logs/s$s.log 2>&1; done; touch logs/all.done
