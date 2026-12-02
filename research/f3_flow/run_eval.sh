#!/bin/bash
# run_eval.sh NAME POOLDIR WORKERS : eval builds/NAME on pool; res/NAME.<pool>.json ; stderr F3D lines -> res/NAME.<pool>.f3d
N=$1; P=$2; W=${3:-30}; W0=/data/backups/rganapa/Sebastian/eecs116_projects/research/f3_flow; PN=$(basename $P)
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W0/res/$N.$PN.json ] && exit 0
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py f3_${N} $W0/builds/$N/solution.wasm $P $W > $W0/logs/$N.$PN.log 2>&1
cp evals/f3_${N}__$PN.json $W0/res/$N.$PN.json
for d in evals/f3_${N}/$PN/*/*/report/logs/*/stderr.txt; do e=$(echo $d | awk -F/ "{print \$(NF-5)}"); grep "^F3D" $d | sed "s/^/$e /"; done > $W0/res/$N.$PN.f3d
touch $W0/res/$N.$PN.done
