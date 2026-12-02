#!/bin/bash
# bld.sh NAME "DEFS": builds NAME_r0..r2 (PIXEL_STD 0.6/0.606/0.594) from srcs/f1c.c
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/f1_adaptive_fe
p=(0.6 0.606 0.594)
for k in 0 1 2; do n=$1_r$k
  sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" srcs/f1c.c > srcs/$n.c
  [ -f builds/$n/solution.wasm ] || python3 mk.py $n "$2" srcs/$n.c | tail -1
done
