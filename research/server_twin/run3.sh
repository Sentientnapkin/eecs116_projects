#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=4.0e6 P1A_CAL=1 TA_MODE=0 RG_ON=1"
cfgs=(); for f in "0 35" "0 45" "0 52" "1 10" "1 25" "1 45"; do set -- $f; for p in 0 1; do cfgs+=("rg${1}_${2}_p$p|RG_FEAT=$1 RG_THR=$2 RG_POL=$p"); done; done
printf '%s\n' "${cfgs[@]}" | xargs -P 6 -I{} bash -c 'c="{}"; bash bld.sh "${c%%|*}" srcs/rgvar.c "'"$F2"' ${c#*|}" > logs/b_${c%%|*}.log 2>&1'
for c in "${cfgs[@]}"; do echo ${c%%|*}; done > logs/rg_names.txt
touch logs/rgbuilds.done
S=$PWD
ev(){ n=$1; for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.done ] && continue
 (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm $S/pools/server_twin_72 36 > $S/logs/$m.log 2>&1) && touch logs/$m.done; done; }
export -f ev; export S
cat logs/rg_names.txt | xargs -P 2 -I{} bash -c 'cd $S; ev {}'
touch logs/run3.done
