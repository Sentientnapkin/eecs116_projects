#!/bin/bash
# v.sh NAME NETSRC "flags" [PSCALE] [PIXEL_STD] : build variant (net source nets/X.c or base_sn0.c)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj
mkdir -p srcs; sed "${6:-s/xx/xx/};s/^#define LV_PSCALE 1.35/#define LV_PSCALE ${4:-1.35}/; s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${5:-0.6}/" $2 > srcs/$1.c
./b.sh $1 "GOV_B=1e9 GOV_UMAX=1000 $3" srcs/$1.c
