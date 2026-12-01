#!/bin/bash
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
DEFS="R7_FG=1 R7_FGN=20 R7_FGC=0.355 R7_FGTH=0 R7_F_PERIOD=6 R7_F_GAP=5 R7_F_PSCALE=1.7"
bash $H/mkfinal.sh "$DEFS" $H/r7-worst.wasm
bash $H/r7tools/es.sh $H/r7-worst.wasm r7final $H/sets_heldout_s3.txt | tail -1
bash $H/r7tools/es.sh $H/r7-worst.wasm r7final $H/pool2_s3v3te64.txt | tail -1
