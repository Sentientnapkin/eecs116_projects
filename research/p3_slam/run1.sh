#!/bin/bash
# run1.sh NAME "EXTRA DEFS" POOLTAG(forest|v90) [REP=1] : build fc2-g7 + oracle harness, eval, resumable. res/NAME_POOLTAG_rREP.json
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p3_slam; N=$1; T=${3:-forest}; REP=${4:-1}
FL="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=7e6 TA_MODE=3 OR_SEED=$REP $2"
if [ $T = room ]; then POOL=$W/poolroom; export P3TAB=/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1/data/or_tab.bin; elif [ $T = tiny ]; then POOL=$W/pooltiny; export P3TAB=$W/data_forest/or_tab.bin; elif [ $T = forest ]; then POOL=$W/pool; export P3TAB=$W/data_forest/or_tab.bin; else POOL=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90; export P3TAB=/data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1/data/or_tab.bin; fi
if [ $T = forest ] || [ $T = tiny ]; then SRCF=src_or.c; else SRCF=src_or_v90.c; fi; PN=$(basename $POOL); B=${N}_${T}_r$REP
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/res/$B.json ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd $W
[ -f builds/$B/solution.wasm ] || python3 mk3.py $B "$FL" $W/$SRCF >> logs/build.log 2>&1 || { echo BUILD FAIL $B; exit 1; }
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py p3_${B} $W/builds/$B/solution.wasm $POOL 8 > $W/logs/$B.log 2>&1
cp evals/p3_${B}__$PN.json $W/res/$B.json
grep -rh "^ORL" evals/p3_${B}/ 2>/dev/null | tail -n 400 > $W/res/$B.orl
rm -rf evals/p3_${B}__$PN.json evals/p3_${B}
echo "$2" > $W/builds/$B/extra.txt
