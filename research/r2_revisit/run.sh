#!/bin/bash
# run.sh NAME "FLAGS" : build src_rv.c with FLAGS + g5 flags, eval val90 (resumable)
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit; N=$1; FL=$2
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=5e6"
[ -f $W/res/$N.json ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
cd $W/../paradigm_diag/stage1
[ -f $W/builds/$N/solution.wasm ] || python3 - "$N" "$F2 $FL" <<'PY' >> $W/logs/build.log 2>&1 || { echo BUILD FAIL $N; exit 1; }
import sys,re
s=open('mk3.py').read().replace("P/'builds'","Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit/builds')")
sys.argv=['mk3.py',sys.argv[1],sys.argv[2],'/data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit/src_rv.c']
exec(compile(s,'mk3','exec'))
PY
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py rv_${N} $W/builds/$N/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum/pools/val90 8 > $W/logs/$N.log 2>&1
cp evals/rv_${N}__val90.json $W/res/$N.json
