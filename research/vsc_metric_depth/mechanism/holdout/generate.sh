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
"$teacher" -u "$work/generate.py"
CUDA_VISIBLE_DEVICES=5 nice -n 10 python -u gen3/g3.py "$work/roster.json" "$work/generated" 0 2 > "$work/worker0.log" 2>&1 &
worker0=$!
CUDA_VISIBLE_DEVICES=3 nice -n 10 python -u gen3/g3.py "$work/roster.json" "$work/generated" 1 2 > "$work/worker1.log" 2>&1 &
worker1=$!
wait "$worker0"
wait "$worker1"
"$teacher" -u "$work/check_generation.py"
CUDA_VISIBLE_DEVICES=5 "$teacher" -u "$work/evaluate_holdout.py"
