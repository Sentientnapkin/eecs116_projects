#!/bin/bash
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p4_infpt; cd $W; export TMPDIR=/tmp
for c in "v1_m60 60" "v1_m150 150" "v1_m400 400" "v1_m1000 1000"; do set -- $c
  SRC=var_inf.c GOVB=4.0e6 ./bld.sh $1 "P1A_CAL=1 INF_PT=1 INF_SIGF=1.5 INF_DMIN=$2" >> logs/build.log 2>&1; done
for n in v1_m60_r0 v1_m150_r0 v1_m400_r0 v1_m1000_r0; do ./pe.sh $n & done; wait
touch stage2.done
