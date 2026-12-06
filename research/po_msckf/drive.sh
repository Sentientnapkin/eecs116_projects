#!/bin/bash
# drive.sh CFGFILE [SRC] [WORKERS=8]: lines NAME|DEFS ; builds 3 reps, evals pool61 3 reps sequentially (W workers)
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf; CF=$1; SRC=${2:-$P/tav_td.c}; W=${3:-8}
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
while IFS='|' read -r NAME DEFS; do
  [ -z "$NAME" ] && continue; [ -f $P/done/$NAME ] && continue
  for r in 0 1 2; do python3 $P/bld.py $NAME $r "$DEFS" $SRC > $P/logs/b_${NAME}_$r.log 2>&1; mv /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin/builds/po_${NAME}_r$r $P/builds/${NAME}_r$r 2>/dev/null; done
  for r in 0 1 2; do (cd /data/backups/rganapa/Sebastian/gen3 && $PY -B evalpool.py po_${NAME}_r$r $P/builds/${NAME}_r$r/solution.wasm ${POOL:-/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61} $W > $P/logs/e_${NAME}_$r.log 2>&1); done
  touch $P/done/$NAME
done < $CF
touch $P/done/ALL_$(basename $CF)
