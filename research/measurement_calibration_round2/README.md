# Learned relative translation calibration round 2

## Frozen cohorts and provenance

`cal24_manifest.json` freezes 24 public validation flights (8 forest, 8 room, 8 warehouse), selected by SHA256 order within class after excluding the stage-2 model's original frozen VAL24, round-4 screen/confirmation cohorts, and stage-2 depth VAL8. Eligibility required an already-local `gen3/out/keep/*.zip` plus an existing validation image/sensor cache. No TEST745 access and no video download occurred. Cache and ZIP hashes are in the manifest. Every selected flight materialized 477 exact five-frame and ten-frame relative labels through the existing metadata-only label builder; no rows were dropped.

`prepare.py` performs the freeze and materialization. `run.py` loads only allowed causal fields for inference, saves `cal24_predictions.json`, then separately opens target arrays for residual fitting. The model checkpoint is `research/stage2_translation_intermediate/artifacts/checkpoint_best.pt`, SHA256 `daed81a6d935c2c198cee415b0aafe3c7c5a9f7ea76e148d942cedf2e5ce02c2`.

## Calibration and evaluation

All values below use exact K10 pairs. CAL24 fitting estimates pooled residual mean and sample covariance, where residual is predicted minus labeled body-frame displacement. The residual mean is `[0.0290, -0.00334, -0.00218] m`; centered full covariance is stored in `results.json`, with per-axis standard deviations `[0.211, 0.186, 0.172] m`. Component correlations are modest. Adjacent non-overlapping K10 event residual correlations are `[0.527, 0.594, 0.473]`, showing substantial temporal dependence. Error size by predicted-speed proxy bins is also included in `results.json`; no ground-truth class is used by inference.

CAL24 values are fit statistics, not holdout performance. On the separate original frozen VAL24, raw K10 mean endpoint error is `0.25405 m` (RMSE `0.31440 m`). Subtracting the CAL24 mean residual gives `0.25356 m` (RMSE `0.31312 m`), a small improvement only. Covariance metadata alone cannot change point endpoint error; no downstream fusion rerun is claimed because the fusion backend audit is still in progress.

This experiment estimates uncertainty across event rows; the strong adjacent-event correlations mean those rows are not independent. Flight-level uncertainty intervals are not estimated here, and these results do not establish calibration on unseen scenes.
