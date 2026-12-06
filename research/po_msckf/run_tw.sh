#!/bin/bash
# run_tw.sh : twin_72 (v2_72) + val749 for B149 baseline (twin only) and candidate poOC
P=/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf; R=/data/backups/rganapa/Sebastian/eecs116_projects/research
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
cd /data/backups/rganapa/Sebastian/gen3; PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
for k in 0 1 2; do
 [ -f evals/st_s1B149_r${k}__v2_72.json ] || $PY -B evalpool.py st_s1B149_r$k $R/s1_sweeps/final/s1B149_r$k/solution.wasm $R/server_twin/pools/v2_72 20 > $P/logs/tw_b149_$k.log 2>&1
 $PY -B evalpool.py st_poOC_r$k $P/builds/bOC_r$k/solution.wasm $R/server_twin/pools/v2_72 20 > $P/logs/tw_oc_$k.log 2>&1
done
touch $P/logs/tw.done
for k in 0 1 2; do $PY -B evalpool.py st_poOC_r$k $P/builds/bOC_r$k/solution.wasm /data/backups/rganapa/Sebastian/gen3/pools/val749 20 > $P/logs/v749_oc_$k.log 2>&1; done
touch $P/logs/v749.done
