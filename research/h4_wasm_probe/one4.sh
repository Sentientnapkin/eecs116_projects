#!/bin/bash
# one4.sh shape prec rx(0/1) : stride-4 fuel (8 steps)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/h4_wasm_probe
if [ "$3" = 1 ]; then n=builds/$1_$2_s4_sl_rx; o=runs/mrx_$1_$2_s4.json; else n=builds/$1_$2_s4_sl; o=runs/m_$1_$2_s4.json; fi
/data/backups/rganapa/Sebastian/venv-teacher/bin/python measure.py $n/solution.wasm 8 $o >> runs/measure4.log 2>&1
