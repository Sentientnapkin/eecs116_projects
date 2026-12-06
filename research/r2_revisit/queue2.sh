#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/r2_revisit
rm -f builds/*/solution.wasm.keep
# builds must be regenerated for new source: use fresh names
B="OR=1 OR_RV=1 OR_RV_GATE=16.8"
for s in 1 2 3; do
 ./run.sh d1_s$s "$B OR_RV_SP=0.12 OR_RV_SR=0.0524 OR_SEED=$s"
 ./run.sh d2_s$s "$B OR_RV_SP=0.12 OR_RV_SR=0.0524 OR_RV_DET=0.5 OR_SEED=$s"
 ./run.sh d3_s$s "$B OR_RV_SP=0.12 OR_RV_SR=0.0524 OR_RV_DET=0.5 OR_RV_FALSE=0.075 OR_SEED=$s"
done
touch done2
