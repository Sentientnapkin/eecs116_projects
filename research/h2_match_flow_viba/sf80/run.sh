#!/bin/bash
H=/data/backups/rganapa/Sebastian/eecs116_projects/research/h2_match_flow_viba
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf
S=/data/backups/rganapa/Sebastian/eecs116_projects/research/s2_iter/tav_s2.c
for r in 0 1 2; do python3 $P/bld80.py h2sf80 $r "" $S > $H/logs/b_$r.log 2>&1; done
for r in 0 1 2; do (cd /data/backups/rganapa/Sebastian/gen3 && $PY -B evalpool.py h2_sf80_r$r $P/builds/h2sf80_r$r/solution.wasm /data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/pool61 20 > $H/logs/e_$r.log 2>&1); done
touch $H/logs/sf80.done
