#!/bin/bash
# P0C: base x GOV_B x 3 reps on val90. bases: A=r6ta.c TA_MODE=0, B=fc2 (TA_MODE=0), C=fc2_trackage (ta.c TA_MODE=3)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p0c_base
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PL=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools
p=(0.6 0.606 0.594)
for g in 7 5 6 9; do for b in A B C; do for k in 0 1 2; do
  n=${b}_g${g}_r$k; [ -f logs/$n.done ] && continue
  case $b in A) src=r6ta.c; x="TA_MODE=0";; B) src=fc2.c; x="";; C) src=ta.c; x="TA_MODE=3";; esac
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" $src > src_$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk2.py $n "$F2 GOV_B=${g}e6 $x" src_$n.c >> logs/build.log 2>&1
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py fa_p0c_$n $PWD/../eecs116_projects/research/p0c_base/builds/$n/solution.wasm $PL/val90 16 > /data/backups/rganapa/Sebastian/eecs116_projects/research/p0c_base/logs/$n.log 2>&1) && touch logs/$n.done
done; done; done
touch logs/sweep.done
