#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe
for s in a_dpvo b_jamma c1_alltracker c2_memfof d_vits16; do for p in i8 f32; do echo ${s}_${p}_s10_sl; done; done | xargs -P4 -L1 ./flight.sh
touch runs/flights.done
