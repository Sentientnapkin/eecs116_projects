#!/bin/bash
# drive.sh : builds + evals all configs listed in configs3.txt (NAME|DEFS), 3 reps parallel x 8 workers
Y=/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/yr; R=/data/backups/rganapa/Sebastian/eecs116_projects/research
export YSRC=$Y/tavy2.c
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
while IFS='|' read -r NAME DEFS; do
  [ -f $Y/done/$NAME ] && continue
  for r in 0 1 2; do $PY $Y/bld_y.py $NAME "$DEFS" $r > $Y/logs/b_${NAME}_$r.log 2>&1 & done; wait
  for r in 0 1 2; do (cd /data/backups/rganapa/Sebastian/gen3 && $PY -B evalpool.py m1y_${NAME}_r$r $Y/builds/${NAME}_r$r/solution.wasm $Y/../pool61 8 > $Y/logs/e_${NAME}_$r.log 2>&1) & done; wait
  touch $Y/done/$NAME
done < $Y/configs3.txt
touch $Y/done/ALL3
