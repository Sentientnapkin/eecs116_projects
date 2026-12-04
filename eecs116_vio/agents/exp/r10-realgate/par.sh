#!/bin/bash
# par.sh OUTDIR LISTFILE TAG=WASM [TAG=WASM ...] : run each wasm on every zip of LISTFILE with J (default 8) processes
# (run_eps.py), under the heavy-job lock (call via agents/heavy.sh or directly; it takes the lock itself).
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r10-realgate
source ~/.venv/bin/activate
OUT=$1; L=$2; shift 2; J=${J:-8}
mkdir -p $OUT
exec 9> "$HOME/data/.heavy.lock"; echo "waiting for lock"; flock 9; echo "lock $(date +%T)"
for tw in "$@"; do
  tag=${tw%%=*}; w=${tw#*=}
  split -n r/$J -d <(tr -d '\r' < $L | sed '/^$/d') $OUT/.part_${tag}_
  for p in $OUT/.part_${tag}_*; do python $H/run_eps.py $OUT $tag $w $(cat $p) > $p.log 2>&1 & done
  wait
  cat $OUT/.part_${tag}_*.log; rm -f $OUT/.part_${tag}_*
done
