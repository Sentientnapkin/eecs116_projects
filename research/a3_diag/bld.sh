#!/bin/bash
# bld.sh ARM REP PIXSTD -> builds/inj_ARM_REP
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/a3_diag
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
n=inj_$1_$2; mkdir -p srcs; sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD $3/" inj.c > srcs/$n.c
python3 mk2.py $n "$F2 GOV_B=1e9 GOV_UMAX=1000 LV_PERIOD=30 TC_GAP=5 VTINJ_TAB=\\\"$PWD/tabs/$1.bin\\\"" srcs/$n.c | tail -1
