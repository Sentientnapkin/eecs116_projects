#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest
while [ ! -f sweep2.done ]; do sleep 20; done
sed 's#research/final_accum/pools/\$P#research/final_accum/pools/$P#; s#final_accum/pools/\$P#final_accum/pools/$P#' cfg.sh > /dev/null
ln -sfn /data/backups/rganapa/Sebastian/gen3/pools/val749 ../final_accum/pools/val749_p2a 2>/dev/null
./cfg.sh ep30 "EP_ON=1 EP_PX=3.0" val749_p2a "0"
./cfg.sh ep15 "EP_ON=1 EP_PX=1.5" val749_p2a "0"
touch sweep3.done
