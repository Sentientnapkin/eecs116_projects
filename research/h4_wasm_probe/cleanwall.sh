#!/bin/bash
# serial-ish clean wall: stride 10 sliced, 10 steps (one kf)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe
for s in a_dpvo b_jamma c1_alltracker d_vits16 c2_memfof; do for p in i8 f32; do for rx in "" _rx; do
 /data/backups/rganapa/Sebastian/venv-teacher/bin/python measure.py builds/${s}_${p}_s10_sl$rx/solution.wasm 10 runs/w_${s}_${p}$rx.json 2>&1 | grep maxfuel >> runs/cleanwall.log
done; done; done
touch runs/cleanwall.done
