#!/bin/bash
C=/data/backups/rganapa/Sebastian/eecs116_projects/research/c0_ceiling
. /data/backups/rganapa/Sebastian/c0_venv/bin/activate; . $C/ext/env.sh
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$X/dbow_inst/lib CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$C/ext/dpvo
mkdir -p $C/out/dpvo_$2/$1; timeout 3000 python $C/scripts/run_dpvo.py $1 $2 > $C/out/dpvo_$2/$1/log.txt 2>&1
