#!/bin/bash
# drive.sh CFG [W=4] : lines NAME|DEFS ; build 3 reps (sf80 flags + defs), eval pool61 3 reps sequentially
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/h5_inertial_stack; CF=$1; W=${2:-4}
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
while IFS='|' read -r NAME DEFS; do
  [ -z "$NAME" ] && continue; [ -f $P/done/$NAME ] && continue
  for r in 0 1 2; do python3 $P/bld.py $NAME $r "$DEFS" $P/${SRC:-tav_h5.c} > $P/logs/b_${NAME}_$r.log 2>&1; done
  if [ -z "$NOEVAL" ] && [ "${NAME#h5off}" = "$NAME" ]; then
  for r in 0 1 2; do (cd /data/backups/rganapa/Sebastian/gen3 && $PY -B evalpool.py h5_${NAME}_r$r $P/builds/${NAME}_r$r/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61 $W > $P/logs/e_${NAME}_$r.log 2>&1); done; fi
  touch $P/done/$NAME
done < $CF
touch $P/done/ALL_$(basename $CF)
