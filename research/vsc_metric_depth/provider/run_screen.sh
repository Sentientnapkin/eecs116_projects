#!/usr/bin/env bash
set -euo pipefail
cd /data/backups/rganapa/Sebastian/eecs116_projects
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
OUT=research/vsc_metric_depth/provider/screen
mkdir -p "$OUT"
"$PY" research/stage1_20261128/storage/capacity_gate.py check
for eid in s3v3va-fo-9300452 s3v3va-ro-9300005 s3v3va-wa-9300300; do
  cache="$OUT/$eid.npz"
  if [[ ! -f "$cache" || ! -f "$OUT/$eid.json" ]]; then
    "$PY" -u research/vsc_metric_depth/provider/build_cache.py "/data/backups/rganapa/Sebastian/gen3/out/keep/$eid.zip" "$cache"
  fi
  "$PY" research/vsc_metric_depth/provider/diagnostics.py "/data/backups/rganapa/Sebastian/gen3/out/keep/$eid.zip" "$cache" "$OUT/$eid.diagnostics.json"
done
