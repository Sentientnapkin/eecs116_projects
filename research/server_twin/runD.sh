#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=$PWD
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0"
for t in 100 200 400; do
 bash bld.sh g38d$t srcs/tav.c "$F GOV_B=3.8e6 DETECT_MIN_SCORE=$t" > logs/bD_g$t.log 2>&1 &
 bash bld.sh vd0d$t srcs/tav.c "$F GOV_B=4.0e6 DETECT_MIN_SCORE=$t" > logs/bD_v$t.log 2>&1 &
done; wait
N="g38d100 g38d200 g38d400 vd0d100 vd0d200 vd0d400"
ev(){ n=$1; P=$2; for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.$P.done ] && continue
 pool=$S/pools/v2_72; [ $P = v749 ] && pool=/data/backups/rganapa/Sebastian/gen3/pools/val749
 (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm $pool 36 > $S/logs/$m.$P.log 2>&1) && touch logs/$m.$P.done; done; }
export -f ev; export S
for n in $N; do echo "$n v2"; done | xargs -P 3 -L1 bash -c 'cd $S; ev $0 $1'
touch logs/D1.done
for n in $N; do echo "$n v749"; done | xargs -P 3 -L1 bash -c 'cd $S; ev $0 $1'
touch logs/D2.done
