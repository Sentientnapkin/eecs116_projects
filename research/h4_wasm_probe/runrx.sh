#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for s in a_dpvo b_jamma c1_alltracker c2_memfof d_vits16; do for p in f32 i8; do for st in 2 5 10; do $PY bld.py $s $p $st sl rx >/dev/null 2>&1; done; done; done
for s in a_dpvo b_jamma c1_alltracker c2_memfof d_vits16; do for p in i8 f32; do for st in 10 5 2; do echo "$s $p $st"; done; done; done | xargs -P4 -L1 ./one_rx.sh
touch runs/rx.done
