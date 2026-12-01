#!/bin/bash
# Wait for the 749-flight validation pool, then score the budget builds on it (server-weighted via ../wscore.py).
# ref = snace_vsc, e3 = fc, s11 = fc2, g5/g7/g9 = fc2 at GOV_B 5/7/9e6.
cd /data/backups/rganapa/Sebastian/gen3
until [ -f pools/val749.done ]; do sleep 300; done
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf
W=/data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
for b in ref s11 g5 g9 e3 g7; do
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  ../venv-teacher/bin/python -B evalpool.py fa_$b $W/builds/$b/solution.wasm pools/val749 8 > $W/logs/$b.val749.log 2>&1
done
cd $W/..; python3 wscore.py fa_ref fa_s11 fa_g5 fa_g9 fa_e3 fa_g7 --pool val749 > $W/val749_baseline.txt; touch $W/val749_baseline.done
