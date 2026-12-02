#!/bin/bash
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf; R=/data/backups/rganapa/Sebastian/eecs116_projects/research
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3; PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for n in bM1 bR1 bROC; do for k in 0 1 2; do $PY -B evalpool.py st_po${n}_r$k $P/builds/${n}_r$k/solution.wasm $R/server_twin/pools/v2_72 15 > $P/logs/tw2_${n}_$k.log 2>&1; done; done
touch $P/logs/tw2.done
