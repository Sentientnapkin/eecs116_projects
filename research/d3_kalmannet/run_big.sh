#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/d3_kalmannet
while [ ! -f logs/all.done ]; do sleep 20; done
export CUDA_VISIBLE_DEVICES=6
/data/backups/rganapa/Sebastian/venv-teacher/bin/python gm_big.py --seed 0 --tag big0 --it0 400 --it1 2500 --const_ctl 0 > logs/big0.log 2>&1; touch logs/big.done
