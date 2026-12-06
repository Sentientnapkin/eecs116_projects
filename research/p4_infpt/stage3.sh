#!/bin/bash
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/p4_infpt; cd $W; export TMPDIR=/tmp
SRC=var_inf.c GOVB=4.0e6 ./bld.sh a2 "P1A_CAL=1 INF_PT=1 INF_SIGF=1.5 INF_DMIN=60 INF_ANG=2" >> logs/build.log 2>&1
SRC=var_inf.c GOVB=4.0e6 ./bld.sh a1 "P1A_CAL=1 INF_PT=1 INF_SIGF=2 INF_DMIN=200 INF_ANG=1" >> logs/build.log 2>&1
for b in "a2_r0 a2_r1 a2_r2 a1_r0" "a1_r1 a1_r2 v1_m60_r1 v1_m60_r2"; do for n in $b; do ./pe.sh $n & done; wait; done
touch stage3.done
