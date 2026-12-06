#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=$PWD
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0"
bash bld.sh vd0rc40 srcs/tav.c "$F GOV_B=4.0e6 P1A_ROWCAP=40" > logs/bC1.log 2>&1 &
bash bld.sh vd0rc25 srcs/tav.c "$F GOV_B=4.0e6 P1A_ROWCAP=25" > logs/bC2.log 2>&1 &
bash bld.sh vd0gb38 srcs/tav.c "$F GOV_B=3.8e6" > logs/bC3.log 2>&1 &
wait
# val749 for vd0 in parallel with twin evals of new ones
(bash run2.sh vd0 >/dev/null 2>&1) &
ev(){ n=$1; for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.v2.done ] && continue
 (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm $S/pools/v2_72 36 > $S/logs/$m.v2.log 2>&1) && touch logs/$m.v2.done; done; }
export -f ev; export S
printf '%s\n' vd0rc40 vd0rc25 vd0gb38 | xargs -P 2 -I{} bash -c 'cd $S; ev {}'
wait; touch logs/C.done
