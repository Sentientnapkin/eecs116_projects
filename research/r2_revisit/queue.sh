#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit
for s in 2 3; do ./run.sh real_s$s "OR=1 OR_RV=1 OR_SEED=$s"; done
for s in 1 2 3; do ./run.sh perf_s$s "OR=1 OR_RV=1 OR_RV_SP=0 OR_RV_SR=0 OR_SEED=$s"; done
./run.sh noinfl_s1 "OR=1 OR_RV=1 OR_RV_INFL=0 OR_SEED=1"
./run.sh off_s1 "OR=1 OR_RV=0 OR_SEED=1"
touch done
