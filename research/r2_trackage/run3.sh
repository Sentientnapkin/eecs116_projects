#!/bin/bash
# stage 3 (c/o sweeps; MAX_CLONES/MAX_OBS made -D overridable): 3 reps (PIXEL_STD 0.6/0.606/0.594) of each config on val90
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_trackage
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1"
rep(){ # name flags srcbase
  for k in 0 1 2; do p=(0.6 0.606 0.594); n=$1_r$k
    sed "s/^#define PIXEL_STD 0.6\$/#define PIXEL_STD ${p[$k]}/" $3 > src_$n.c
    [ -f builds/$n/solution.wasm ] || python3 mk2.py $n "$F2 $2" src_$n.c >> logs/build.log 2>&1; ./ev.sh $n val90; done; }
rep base_c6o8 "GOV_B=5e6 MAX_CLONES=6 MAX_OBS=8" base.c
rep base_c12o12 "GOV_B=5e6 MAX_CLONES=12 MAX_OBS=12" base.c
rep ta_c6o8_m3 "GOV_B=5e6 MAX_CLONES=6 MAX_OBS=8 TA_MODE=3" ta.c
rep ta_c6o8_m2 "GOV_B=5e6 MAX_CLONES=6 MAX_OBS=8 TA_MODE=2" ta.c
rep ta_c12o12_m3 "GOV_B=5e6 MAX_CLONES=12 MAX_OBS=12 TA_MODE=3" ta.c
rep ta_c12o12_m2 "GOV_B=5e6 MAX_CLONES=12 MAX_OBS=12 TA_MODE=2" ta.c
touch logs/stage3.done
