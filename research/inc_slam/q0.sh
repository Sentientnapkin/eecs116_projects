#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/inc_slam
for n in t0_r0 v0n_r0 v0z_r0 v0a_r0; do ./ev.sh $n /data/backups/rganapa/Sebastian/eecs116_projects/research/p0b_forest_oracle/pool 10 & done; wait; touch logs/q0.done
