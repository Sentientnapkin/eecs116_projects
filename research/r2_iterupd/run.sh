#!/bin/bash
# run.sh : build + eval val90 (resumable). base g5/g7 reps; iterated variants ITER_UPD=2/3 (ITER_TH=0 always iterate, ITER_BACK=1 divergence fallback)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_iterupd
FL="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
PX=("" "PIXEL_STD=0.606" "PIXEL_STD=0.594"); RS=("" "_r1" "_r2")
b(){ [ -f builds/$1/solution.wasm ] || python3 mk.py $1 "$2" src/tun3.c >> logs/build.log 2>&1; ./ev.sh $1 val90; }
for i in 0 1 2; do
  b base5${RS[$i]} "$FL GOV_B=5e6 ${PX[$i]}"
  b it2_5${RS[$i]} "$FL GOV_B=5e6 ITER_UPD=2 ITER_TH=0 ITER_BACK=1.0 ${PX[$i]}"
done
for i in 0 1 2; do b it3_5${RS[$i]} "$FL GOV_B=5e6 ITER_UPD=3 ITER_TH=0 ITER_BACK=1.0 ${PX[$i]}"; done
for i in 0 1 2; do
  b base7${RS[$i]} "$FL GOV_B=7e6 ${PX[$i]}"
  b it2_7${RS[$i]} "$FL GOV_B=7e6 ITER_UPD=2 ITER_TH=0 ITER_BACK=1.0 ${PX[$i]}"
done
touch logs/ALL.done
