#!/bin/bash
# prof.sh WASM OUTDIR : per-phase per-frame fuel profile on all val90 flights (xargs, no multiprocessing: /dev/shm is full)
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf VIOBENCH_PNG_CACHE=0 PYTHONPATH=/dev/shm/sebastian-vio/viobench
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd /tmp && ls $W/../final_accum/pools/val90/*.zip | xargs -P 24 -I{} /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B $W/prof1.py $1 $2 {} > $W/logs_prof.txt 2>&1; touch $W/prof.done
