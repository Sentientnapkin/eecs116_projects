#!/usr/bin/env bash
# Replay the existing rosters with repaired telemetry, then screen fresh models.
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
export TMPDIR=/tmp
export HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf
export HF_DATASETS_CACHE="$HF_HOME"
export VIOBENCH_NATIVE_DIR=/tmp/snace-v3-native
export VIOBENCH_SHARED_CACHE=/tmp/snace-v3-wasmtime-cache
export V3_DATA_ROOT="$base/dataset/health_v3"
export V3_RUN_ROOT="$base/pilot_runs_v3_health"
py=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
trainer=/home/rganapa/miniforge3/envs/lerobot/bin/python
mkdir -p "$V3_DATA_ROOT" "$V3_RUN_ROOT"
exec 9>"$V3_DATA_ROOT/pipeline.lock"
flock -n 9
status() {
    printf '{"phase":"%s","pid":%d}\n' "$1" "$$" > "$V3_DATA_ROOT/status.tmp"
    mv "$V3_DATA_ROOT/status.tmp" "$V3_DATA_ROOT/status.json"
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$1"
}
trap 'status failed' ERR
grep -q 'Parity check PASSED.' dataset/parity_v3_health.log
status exporting
"$py" -u dataset/export_v3_queue.py --split val90 --workers 8 > "$V3_DATA_ROOT/val90.log" 2>&1 &
val_pid=$!
"$py" -u dataset/export_v3_queue.py --split train --workers 4 > "$V3_DATA_ROOT/train.log" 2>&1 &
train_pid=$!
val_rc=0
train_rc=0
wait "$val_pid" || val_rc=$?
wait "$train_pid" || train_rc=$?
if (( val_rc != 0 || train_rc != 0 )); then
    echo "Export failed. Validation exit $val_rc, training exit $train_rc." >&2
    status failed
    exit 1
fi
status verifying
"$py" dataset/finalize_v3.py
"$py" dataset/audit_v3_columns.py --root "$V3_DATA_ROOT" --require-health \
    --out "$V3_DATA_ROOT/column_audit.json" > "$V3_DATA_ROOT/column_audit.log"
status screening
"$trainer" -u screen_v3.py --device cuda --gpu 3 --kinds gru tcn set
status complete
