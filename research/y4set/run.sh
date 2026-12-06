#!/bin/bash
# run.sh ARM BASE : arm in {Y,N,YN,Y-gap,Y-per,Y-psc,Y-ns,YN-...}; builds+evals 3 reps on val90 (resumable)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/y4set
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
ARM=$1; B=$2
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
[ $B = g5 ] && F2="$F2 GOV_B=5e6"
Y="TC_GAP=5 LV_PERIOD=30 LV_PSCALE=0.7 NS_GEN=1"
case $ARM in
 N) FL="$F2"; SRC=srcs/a2r.c;;
 Y) FL="$F2 $Y"; SRC=../final_accum/best/snace_vsc_fc2.c;;
 YN) FL="$F2 $Y"; SRC=srcs/a2r.c;;
 Y-gap) FL="$F2 LV_PERIOD=30 LV_PSCALE=0.7 NS_GEN=1"; SRC=../final_accum/best/snace_vsc_fc2.c;;
 Y-per) FL="$F2 TC_GAP=5 LV_PSCALE=0.7 NS_GEN=1"; SRC=../final_accum/best/snace_vsc_fc2.c;;
 Y-psc) FL="$F2 TC_GAP=5 LV_PERIOD=30 NS_GEN=1"; SRC=../final_accum/best/snace_vsc_fc2.c;;
 Y-ns) FL="$F2 TC_GAP=5 LV_PERIOD=30 LV_PSCALE=0.7"; SRC=../final_accum/best/snace_vsc_fc2.c;;
esac
k=0
for p in 0.6 0.606 0.594; do
 n=y4_${ARM}_${B}_r$k; k=$((k+1))
 [ -f logs/$n.done ] && continue
 sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD $p/" $SRC > srcs/$n.c
 python3 mk2.py $n "$FL" srcs/$n.c >> logs/build.log 2>&1 || { echo buildfail $n; continue; }
 while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
 /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B ../../gen3/evalpool.py $n builds/$n/solution.wasm ../final_accum/pools/val90 16 > logs/$n.log 2>&1 && touch logs/$n.done
done
