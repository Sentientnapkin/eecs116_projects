#!/bin/bash
# build g5+OR harness with RVD dump, run on the 22 val90 room flights; stderr kept under gen3/evals/rv_dump
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=5e6"
cd $W/../paradigm_diag/stage1
python3 mk3.py rvdump "$F2 OR=1 RVD=1 RVD_OFF=${OFF:-0}" $W/src_dump.c
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py rvdump /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1/builds/rvdump/solution.wasm $W/pool_room 8 > $W/logs/rvdump.log 2>&1
