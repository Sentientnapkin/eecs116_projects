#!/bin/bash
# sweep.sh VARIANTS_FILE POOL : build (if needed) + eval each variant sequentially; resumable
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/adaptive_trust
while IFS='|' read n d; do
  [ -z "$n" ] && continue
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$d" ${SRC:-base.c} >> logs/build.log 2>&1
  ./ev.sh $n $2
done < $1
touch logs/$(basename $1).$2.done
