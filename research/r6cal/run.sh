#!/bin/bash
# r6ta.c + P1A_CAL calibrated governor, GOV_B sweep; val749 rep0 for all, then reps 1,2; compare vs cal40
D=/data/backups/rganapa/Sebastian/eecs116_projects/research/r6cal; cd $D; mkdir -p logs
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
p=(0.6 0.606 0.594); G="30 35 40"
for g in $G; do for k in 0 1 2; do n=r6cal$g\_r$k
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" r6cal.c > logs/src_$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk2.py $n "TA_MODE=3 P1A_CAL=1 GOV_B=${g:0:1}.${g:1:1}e6" logs/src_$n.c >> logs/build.log 2>&1 &
done; done; wait
e(){ cd /data/backups/rganapa/Sebastian/gen3; [ -f evals/fa_$1__val749.json ] || ../venv-teacher/bin/python -B evalpool.py fa_$1 $D/builds/$1/solution.wasm pools/val749 $2 > $D/logs/$1.log 2>&1; }
for g in $G; do e r6cal${g}_r0 60 & done; wait
cd $D/..; python3 wscore.py fa_r6cal30_r0 fa_r6cal35_r0 fa_r6cal40_r0 fa_cal40_r0 --pool val749 > $D/rep0.txt 2>&1
for g in $G; do for k in 1 2; do e r6cal${g}_r$k 30 & done; done; wait
cd $D/..; for g in $G; do echo fa_r6cal${g}_r0+fa_r6cal${g}_r1+fa_r6cal${g}_r2; done | xargs python3 wscore.py fa_cal40_r0+fa_cal40_r1+fa_cal40_r2 --pool val749 > $D/result.txt 2>&1
touch $D/done
