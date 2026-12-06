#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/server_twin
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
R=/data/backups/rganapa/Sebastian/eecs116_projects/research
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
[ -f logs/fetch.done ] || { /data/backups/rganapa/Sebastian/venv-teacher/bin/python fetch.py > logs/fetch.log 2>&1 && touch logs/fetch.done; }
# builds (all new ones; existing p1a/r2 builds reused)
bash bld.sh cal40ta0 $R/p1a_spikes/var.c "$F2 VVP_DEFER=1 VVP_DEFER2=1 GOV_B=4.0e6 TA_MODE=0 P1A_CAL=1" > logs/b1.log 2>&1
bash bld.sh r6f2 $R/r2_trackage/r6ref.c "$F2 GOV_B=7e6" > logs/b2.log 2>&1
bash bld.sh fc2nodef $R/r2_trackage/base.c "$F2 VVP_DEFER=0 GOV_B=7e6" > logs/b3.log 2>&1
# link reused builds
for pair in "cal40:$R/p1a_spikes/builds/cal40" "r6ref:$R/r2_trackage/builds/r6ref" "r6ta3:$R/r2_trackage/builds/r6ta_m3" "fc2g7:$R/r2_trackage/builds/base_g7" "fc2ta3g7:$R/r2_trackage/builds/ta_g7_m3"; do
  for k in 0 1 2; do mkdir -p builds/${pair%%:*}_r$k; ln -sf ${pair#*:}_r$k/solution.wasm builds/${pair%%:*}_r$k/solution.wasm; done; done
touch logs/builds.done
for n in cal40 cal40ta0 r6ref r6f2 fc2nodef fc2g7 fc2ta3g7 r6ta3; do for k in 0 1 2; do
  m=${n}_r$k; [ -f logs/$m.done ] && continue
  while [ $(cut -d. -f1 /proc/loadavg) -gt 170 ]; do sleep 60; done
  (cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py st_$m $PWD/../eecs116_projects/research/server_twin/builds/$m/solution.wasm $PWD/../eecs116_projects/research/server_twin/pools/server_twin_72 36 > ../eecs116_projects/research/server_twin/logs/$m.log 2>&1) && touch logs/$m.done
done; done
touch logs/run1.done
