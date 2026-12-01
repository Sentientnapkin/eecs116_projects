#!/bin/bash
# par5.sh OUTDIR LISTFILE : vpar5.py over the flights in LISTFILE (zip paths), 8 processes, under the heavy-job lock
source ~/.venv/bin/activate
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
OUT=$1; L=$2
exec 9> "$HOME/data/.heavy.lock"; echo "waiting for lock"; flock 9; echo "lock $(date +%T)"
rm -rf $OUT; mkdir -p $OUT; split -n r/${J:-8} -d "$L" "$OUT/part_"
for p in $OUT/part_*; do ( cd /tmp && python -I $H/tools/vpar5.py $OUT $(cat $p) > $p.log 2>&1 ) & done; wait
grep -h -E "Error|Traceback" $OUT/part_*.log | head -3 || true
echo "done $(date +%T) $(ls $OUT/*.npz | wc -l) flights"
