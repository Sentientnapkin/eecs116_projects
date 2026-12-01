#!/usr/bin/env bash
set -euo pipefail
ROOT=/data/backups/rganapa/Sebastian/eecs116_projects
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" research/fusion_consistency_round2/run_reset_diagnostic.py --predictions "$ROOT/research/stage2_translation_adapter/artifacts/local_oracle/gt_k10_labels.json" --local-oracle-label-artifact --sigma 0.35 --output-root "$ROOT/research/fusion_consistency_round2/reset_on_sigma_0p35" --status-output "$ROOT/research/fusion_consistency_round2/reset_on_sigma_0p35/status.json"
"$PY" research/fusion_consistency_round2/run_reset_diagnostic.py --predictions "$ROOT/research/stage2_translation_adapter/artifacts/local_oracle/gt_k10_labels.json" --local-oracle-label-artifact --sigma 0.02 --output-root "$ROOT/research/fusion_consistency_round2/reset_on_sigma_0p02" --status-output "$ROOT/research/fusion_consistency_round2/reset_on_sigma_0p02/status.json"
