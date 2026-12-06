#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1
for sg in 0.10 0.03 0.25 0.06 0.15; do
 for ev in 2 1 5; do
  rate=$((20/ev))
  ./run1.sh va_${rate}_${sg} "OR=1 OR_VEL_ON=1 OR_VEL=$sg OR_VEL_EV=$ev"
  ./run1.sh vr_${rate}_${sg} "OR=1 OR_VEL_ON=1 OR_VEL=$sg OR_VEL_EV=$ev LV_PERIOD=0"
 done
done
./run1.sh c_0.5 "OR=1 OR_COR=1 OR_COR_PX=0.5"
./run1.sh c_0.2 "OR=1 OR_COR=1 OR_COR_PX=0.2"
./run1.sh c_1.0 "OR=1 OR_COR=1 OR_COR_PX=1.0"
./run1.sh c_0.0 "OR=1 OR_COR=1 OR_COR_PX=0.0"
./run1.sh c_0.5_ps35 "OR=1 OR_COR=1 OR_COR_PX=0.5 PIXEL_STD=0.35 FC_RMAX=0.35"
./run1.sh c_0.5_drop3 "OR=1 OR_COR=1 OR_COR_PX=0.5 OR_COR_REJ=3.0 OR_COR_DROP=1"
touch logs/queue1.done
