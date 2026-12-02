#!/bin/bash
# runE.sh : round-4 builds and twin evals. Names read from logs/E_names.txt after build
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
S=$PWD
F="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0"
: > logs/E_cfg.txt
for W in 100 50 25; do for L in 25 30; do echo "cw1w${W}l$L|CW_MODE=1 CW_W=$W CW_L=$L GOV_B=3.8e6" >> logs/E_cfg.txt; done; done
for W in 100 50; do for L in 25 30; do echo "cw2w${W}l$L|CW_MODE=2 CW_W=$W CW_L=$L GOV_B=3.8e6" >> logs/E_cfg.txt; done; done
for G in 4.2 4.6 5.0 5.5; do echo "gb${G/./}|GOV_B=${G}e6" >> logs/E_cfg.txt; echo "gd${G/./}|GOV_B=${G}e6 DETECT_MIN_SCORE=100" >> logs/E_cfg.txt; done
cat logs/E_cfg.txt | xargs -P 8 -I{} bash -c 'c="{}"; bash bld.sh ${c%%|*} srcs/cw.c "'"$F"' ${c#*|}" > logs/bE_${c%%|*}.log 2>&1'
cut -d'|' -f1 logs/E_cfg.txt > logs/E_names.txt
touch logs/E_builds.done
ev(){ n=$1; P=$2; for k in 0 1 2; do m=${n}_r$k; [ -f logs/$m.$P.done ] && continue
 pool=$S/pools/v2_72; [ $P = v749 ] && pool=/data/backups/rganapa/Sebastian/gen3/pools/val749
 (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $S/builds/$m/solution.wasm $pool 34 > $S/logs/$m.$P.log 2>&1) && touch logs/$m.$P.done; done; }
export -f ev; export S
cat logs/E_names.txt | while read n; do echo "$n v2"; done | xargs -P 4 -L1 bash -c 'cd $S; ev $0 $1'
touch logs/E1.done
