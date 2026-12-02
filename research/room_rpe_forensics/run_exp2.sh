#!/bin/bash
# run_exp.sh : builds + 3-rep evals of each config on pool_all (hi24 + ctl10 + val90 rooms); resumable
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/room_rpe_forensics
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
R=$PWD
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=4.0e6 TA_MODE=0 P1A_CAL=1"
p=(0.6 0.606 0.594)
while read name extra; do
 [ -z "$name" ] && continue
 for k in 0 1 2; do
  n=${name}_r$k; [ -f logs/v_$n.done ] && continue
  mkdir -p srcs; sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" dump.c > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$F2 $extra" srcs/$n.c > logs/b_$n.log 2>&1
  while [ $(cut -d. -f1 /proc/loadavg) -gt 150 ]; do sleep 30; done
  (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py rv_$n $R/builds/$n/solution.wasm /data/backups/rganapa/Sebastian/gen3/pools/val749 36 > $R/logs/v_$n.log 2>&1) && touch logs/v_$n.done
 done
done < configs2.txt
touch logs/exp2.done
