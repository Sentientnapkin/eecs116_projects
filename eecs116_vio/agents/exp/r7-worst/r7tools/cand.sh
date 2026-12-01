#!/bin/bash
# cand.sh NAME "DEFS" [SRC=r6.c] [SETS="heldout"] : build cands/NAME.wasm (mk6.sh SRC with -D DEFS), viobench check, eval on each set
#   sets: heldout = sets_heldout_s3.txt, pool2 = pool2_s3v3te64.txt. Results -> results/NAME__<set>.json
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
NAME=$1; DEFS=$2; SRC=${3:-r6.c}; SETS=${4:-heldout}
D=""; for d in $DEFS; do D="$D -D$d"; done
W=$H/cands/$NAME.wasm
if [ ! -f $W ] || [ -n "$REBUILD" ]; then bash $H/mk6.sh $H/$SRC $W "$D" > /dev/null; fi
source ~/.venv/bin/activate
echo "$NAME $(sha256sum $W | cut -c1-16) check: $(viobench check $W 2>&1 | tail -1)"
for s in $SETS; do
  case $s in heldout) F=$H/sets_heldout_s3.txt;; pool2) F=$H/pool2_s3v3te64.txt;; *) F=$s;; esac
  bash $H/r7tools/es.sh $W $NAME $F | tail -1
done
