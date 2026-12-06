#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe
/data/backups/rganapa/Sebastian/venv-teacher/bin/python measure.py builds/$1_$2_s$3_sl_rx/solution.wasm $((2*$3)) runs/mrx_$1_$2_s$3.json >> runs/measure_rx.log 2>&1
