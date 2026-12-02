#!/bin/bash
# bld.sh NAME SRC "DEFS" : builds NAME_r0.._r2 (PIXEL_STD 0.6/0.606/0.594) into server_twin/builds (skips existing)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
p=(0.6 0.606 0.594)
for k in 0 1 2; do n=$1_r$k; mkdir -p srcs
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" $2 > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$3" srcs/$n.c | tail -1
done
