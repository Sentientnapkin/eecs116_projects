#!/bin/bash
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p4_infpt; cd $W; export TMPDIR=/tmp
SRC=var.c GOVB=4.0e6 ./bld.sh base "P1A_CAL=1" >> logs/build.log 2>&1
for c in "s15_d0 1.5 0" "s20_d0 2.0 0" "s30_d0 3.0 0" "s15_d20 1.5 20" "s20_d20 2.0 20" "s30_d20 3.0 20"; do set -- $c
  SRC=var_inf.c GOVB=4.0e6 ./bld.sh $1 "P1A_CAL=1 INF_PT=1 INF_SIGF=$2 INF_D=$3" >> logs/build.log 2>&1
done
for n in base_r0 s15_d0_r0 s20_d0_r0 s30_d0_r0 s15_d20_r0 s20_d20_r0 s30_d20_r0; do ./pe.sh $n; done
touch stage1.done
