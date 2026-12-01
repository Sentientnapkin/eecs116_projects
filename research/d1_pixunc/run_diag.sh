#!/bin/bash
# run_diag.sh : DIAG=2 closed loop on train192 + val90 (stderr OB/CL logs kept in gen3/evals/d1_diag2*)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f logs/dl.done ] || { /data/backups/rganapa/Sebastian/venv-teacher/bin/python dl.py > logs/dl.log 2>&1 && touch logs/dl.done; }
cd /data/backups/rganapa/Sebastian/gen3
for P in val90:/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90 train192:/data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc/train_pool; do
 n=${P%%:*}; d=${P#*:}; W=/data/backups/rganapa/Sebastian/eecs116_projects/research/d1_pixunc
 [ -f $W/logs/diag.$n.done ] && continue
 while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
 /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py d1diag_$n $W/builds/diag2/solution.wasm $d 8 > $W/logs/diag.$n.log 2>&1 && touch $W/logs/diag.$n.done
done
