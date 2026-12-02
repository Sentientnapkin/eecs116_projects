#!/bin/bash
# run_v1.sh LISTFILE POOLNAME : builds (NAME|DEFS lines) then evals each on pool (v2_72 / val749 / val90) 3 reps, 2 jobs x 14 workers
R=/data/backups/rganapa/Sebastian/eecs116_projects/research/f1_adaptive_fe; cd $R
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
L=$1; P=$2
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6"
export F R
cat $L | xargs -P 8 -I{} bash -c 'c="{}"; bash bld.sh ${c%%|*} "$F ${c#*|}" > logs/b_${c%%|*}.log 2>&1'
case $P in v2_72) pool=/data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin/pools/v2_72;; val749) pool=/data/backups/rganapa/Sebastian/gen3/pools/val749;; val90) pool=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90;; esac
export pool P
ev(){ m=$1; [ -f logs/$m.$P.done ] && return; (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $R/builds/$m/solution.wasm $pool 14 > $R/logs/$m.$P.log 2>&1) && touch $R/logs/$m.$P.done; }
export -f ev
cut -d'|' -f1 $L | while read n; do for k in 0 1 2; do echo ${n}_r$k; done; done | xargs -P 2 -I{} bash -c 'ev {}'
touch logs/$(basename $L).$P.done
