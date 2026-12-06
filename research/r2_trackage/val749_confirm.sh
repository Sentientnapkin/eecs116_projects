#!/bin/bash
# Confirm track-age mode 3 on the r6_govb70-like source (GOV_B 7e6) on the 749-flight validation split (rep 0 each).
cd /data/backups/rganapa/Sebastian/gen3; export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf
B=/data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage/builds
for n in r6ref_r0 r6ta_m3_r0; do
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  ../venv-teacher/bin/python -B evalpool.py fa_$n $B/$n/solution.wasm pools/val749 16 > /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage/logs/$n.val749.log 2>&1
done
cd /data/backups/rganapa/Sebastian/eecs116_projects/research; python3 wscore.py fa_r6ref_r0 fa_r6ta_m3_r0 --pool val749 > r2_trackage/val749_confirm.txt 2>&1
python3 final_accum/../../research/final_accum/../wscore.py 2>/dev/null >/dev/null; touch r2_trackage/val749_confirm.done
