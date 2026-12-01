#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
python3 mk2.py f4 "$F2 VVP_DEFER=4" r12/f3d.c >> logs/build.log 2>&1
python3 mk2.py f7 "$F2 VVP_DEFER=7" r12/f3d.c >> logs/build.log 2>&1
python3 mk2.py f4g35 "$F2 VVP_DEFER=4 GOV_B=3.5e6" r12/f3d.c >> logs/build.log 2>&1
python3 mk2.py f4g34 "$F2 VVP_DEFER=4 GOV_B=3.4e6" r12/f3d.c >> logs/build.log 2>&1
for n in f4 f7 f4g35 f4g34; do ./ev.sh $n val90; done
touch logs/step6.done
