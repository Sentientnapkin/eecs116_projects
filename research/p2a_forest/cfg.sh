#!/bin/bash
# cfg.sh NAME "EXTRA DEFS" POOL REPS : build NAME_r{0,1,2} (PIXEL_STD 0.6/0.606/0.594) from solution.c and eval on POOL
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest; N=$1; D=$2; P=${3:-val90}; R=${4:-"0 1 2"}
BASE="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=7e6 TA_MODE=3"
declare -A PS=([0]=0.6 [1]=0.606 [2]=0.594)
cd $W
for k in $R; do n=${N}_r$k
  if [ ! -f builds/$n/solution.wasm ]; then
    sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${PS[$k]}/" solution.c > logs/src_$n.c
    python3 mk2.py $n "$BASE $D" logs/src_$n.c >> logs/build.log 2>&1 || { echo build fail $n; exit 1; }
  fi
  [ -f logs/$n.$P.done ] || { 
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
  (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p2a_${n} $W/builds/$n/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/$P 16 > $W/logs/$n.$P.log 2>&1) && touch logs/$n.$P.done; }
done
cd ..; python3 wscore.py $(for k in $R; do printf "p2a_${N}_r$k+"; done | sed 's/+$//') --pool $P
