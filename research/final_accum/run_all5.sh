#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
for k in 1 2; do p=$([ $k = 1 ] && echo 0.606 || echo 0.594)
 sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD $p/" snace_vsc.c > ref_r$k.c; grep -q "PIXEL_STD $p" ref_r$k.c || exit 1
 sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD $p/" r12/s1e.c > e3_r$k.c; grep -q "PIXEL_STD $p" e3_r$k.c || exit 1
 python3 mk.py ref_r$k "" ref_r$k.c >> logs/build.log 2>&1
 python3 mk2.py e3_r$k "$F2 VVP_DEFER=3" e3_r$k.c >> logs/build.log 2>&1
 for n in e3_r$k ref_r$k; do ./ev.sh $n val90; done
done
for n in e3 ref e3g32; do ./ev.sh $n v3val; done
touch logs/step5.done
