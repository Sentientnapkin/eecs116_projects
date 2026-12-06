#!/bin/bash
# drive.sh CFG : lines NAME|DEFS (defs may include YR=1 YR_TAB="path" YR_S=.. YR_MODE=..). 3 reps build+eval pool61 on sf80+YR. W workers
H=/data/backups/rganapa/Sebastian/eecs116_projects/research/h1_dpvo_vi; W=${W:-8}
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
while IFS='|' read -r NAME DEFS; do
  [ -z "$NAME" ] && continue; [ -f $H/done/$NAME ] && continue
  for r in 0 1 2; do python3 $H/bld.py $NAME $r "$DEFS" > $H/logs/b_${NAME}_$r.log 2>&1; done
  for r in 0 1 2; do (cd /data/backups/rganapa/Sebastian/gen3 && $PY -B evalpool.py h1_${NAME}_r$r $H/builds/${NAME}_r$r/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61 $W > $H/logs/e_${NAME}_$r.log 2>&1); done
  touch $H/done/$NAME
done < $1
touch $H/done/ALL_$(basename $1)
