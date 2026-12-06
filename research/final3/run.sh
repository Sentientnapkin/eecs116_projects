#!/bin/bash
# 3-rep val749 confirmation: ctl (fc2_trackage_g7), C6 (fc2_trackage_g6), cal40 (calibrated governor GOV_B 4e6)
cd /data/backups/rganapa/Sebastian/gen3; export TMPDIR=/tmp
R=/data/backups/rganapa/Sebastian/eecs116_projects/research
e() { [ -f evals/$1__val749.json ] || ../venv-teacher/bin/python -B evalpool.py $1 $2 pools/val749 60 > /tmp/f3_$1.log 2>&1; }
for r in 1 2; do
  e fa_ta_g7_m3_r$r $R/r2_trackage/builds/ta_g7_m3_r$r/solution.wasm
  e fa_p0c_C_g6_r$r $R/p0c_base/builds/C_g6_r$r/solution.wasm
  e fa_cal40_r$r $R/p1a_spikes/builds/cal40_r$r/solution.wasm
done
cd $R; python3 wscore.py fa_ta_g7_m3_r0+fa_ta_g7_m3_r1+fa_ta_g7_m3_r2 fa_p0c_C_g6_r0+fa_p0c_C_g6_r1+fa_p0c_C_g6_r2 fa_cal40_r0+fa_cal40_r1+fa_cal40_r2 --pool val749 > final3/result.txt 2>&1; touch final3/done
