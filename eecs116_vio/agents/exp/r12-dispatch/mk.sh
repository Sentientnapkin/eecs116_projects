#!/bin/bash
# mk.sh SRC.c OUT.wasm "FLAGS" : FLAGS in the teammate's mk.py convention (NAME=v -> -DNAME=v, -mllvm X pairs kept together)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r12-dispatch
set -- "$1" "$2" "$3"
SH=""; DF=""; prev=""
for t in $3; do
  if [ "$prev" = "-mllvm" ]; then SH="$SH -mllvm $t"; prev=""; continue; fi
  if [ "$t" = "-mllvm" ]; then prev=-mllvm; continue; fi
  case "$t" in -*) DF="$DF $t";; *) DF="$DF -D$t";; esac
done
bash $H/bld.sh "$1" "$2" "$DF" "$SH"
