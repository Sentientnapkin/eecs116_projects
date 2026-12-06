#!/bin/bash
C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate; . $C/ext/env.sh
export CUDA_VISIBLE_DEVICES=3
mkdir -p $C/out/dbaf/$1; timeout 3600 python $C/scripts/run_dbaf.py $1 > $C/out/dbaf/$1/log.txt 2>&1
