#!/usr/bin/env bash
set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$work/../../../.." && pwd)
host=$(dirname "$repo")
cd "$repo"
source "$host/gen3/env.sh"
export HYPERLUX_SKIP_BUILD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
teacher="$host/venv-teacher/bin/python"
"$teacher" research/stage1_20261128/storage/capacity_gate.py check
pids=()
for w in 0 1 2 3 4 5; do
  gpu=3
  if (( w % 2 == 0 )); then gpu=5; fi
  CUDA_VISIBLE_DEVICES=$gpu nice -n 10 python -u "$work/remaining_worker.py" "$w" 6 > "$work/remaining-worker$w.log" 2>&1 &
  pids+=("$!")
done
for child in "${pids[@]}"; do wait "$child"; done
original=$(cat "$work/generate.pid")
while kill -0 "$original" 2>/dev/null; do sleep 5; done
if test -f "$work/generated/STOP"; then unlink "$work/generated/STOP"; fi
"$teacher" -u "$work/check_generation.py"
CUDA_VISIBLE_DEVICES=5 "$teacher" -u "$work/evaluate_holdout.py"
