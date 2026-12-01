#!/bin/bash
# dbgrun.sh SRC "DEFS" OUTDIR flight... : build SRC with DEFS (mk6.sh), viobench evaluate each flight (s3match, 8 at a time) -> OUTDIR/<flight>/
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
SRC=$1; DEFS=$2; OUT=$3; shift 3
source ~/.venv/bin/activate
mkdir -p $OUT; WS=ws_r7dbg bash $H/mk6.sh $H/$SRC $OUT/dbg.wasm "$DEFS" > /dev/null
printf "%s\n" "$@" | xargs -P 8 -I{} bash -c "mkdir -p $OUT/{} && cd $OUT/{} && viobench evaluate $OUT/dbg.wasm ~/data/s3match/{}.zip > ev.log 2>&1"
ls $OUT/*/*/logs/*/stderr.txt | wc -l
