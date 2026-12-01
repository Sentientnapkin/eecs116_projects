#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
python3 a2_audit.py run > logs/a2_audit_run.log 2>&1
for s in 2 3; do
 ./run1.sh c_0.5_s$s "OR=1 OR_COR=1 OR_COR_PX=0.5 OR_SEED=$s"
 for m in a r; do
  X=""; [ $m = r ] && X="LV_PERIOD=0"
  ./run1.sh v${m}_10_0.10_s$s "OR=1 OR_VEL_ON=1 OR_VEL=0.10 OR_VEL_EV=2 OR_SEED=$s $X"
  ./run1.sh v${m}_10_0.15_s$s "OR=1 OR_VEL_ON=1 OR_VEL=0.15 OR_VEL_EV=2 OR_SEED=$s $X"
  ./run1.sh v${m}_4_0.25_s$s "OR=1 OR_VEL_ON=1 OR_VEL=0.25 OR_VEL_EV=5 OR_SEED=$s $X"
 done
done
touch logs/queue2.done
