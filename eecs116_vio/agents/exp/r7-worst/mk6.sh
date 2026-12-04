#!/bin/bash
# mk6.sh SRC.c OUT.wasm [EXTRA -D flags] : build an r6 source (r6.c = r5.c with the top flag block made #ifndef-overridable)
#   always with -DR5_PRE=0 (= the r5kc configuration) and r5's -mllvm flags, in WSL workspace ~/ws_r7worst (WS= to override)
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
cd $H
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
bash bld.sh "$1" "$2" "-DR5_PRE=0 $3" "$F2"
