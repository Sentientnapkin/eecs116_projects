# Frozen learned-depth geometry evaluation

This is an offline diagnostic, with eight asset-distinct VAL flights, 160 fixed 0.5 s cache-frame pairs and exact track-centered depth rays. The frozen manifest is copied from the expanded depth manifest; its eight validation asset keys are distinct and absent from that manifest's train set. These flights were used for depth-model validation and model selection, so they are not an untouched generalization test. The evaluator verifies checkpoint manifest hash and its training/validation asset sets before evaluating stage2 checkpoints. The full checkpoint is subject to the same check once its immutable manifest exists. A custom adapter without a `manifest_sha256` cannot establish disjointness from its training set; that must be audited separately.

The five additional flight track files were produced by the same 1x1 ray renderer and LK procedure as `stage3_track_depth_oracle`; the original three files are copied byte-for-byte. The source and GT-projected second-camera rays provide GT-derived visibility, not deployable correspondence validation. No full images were re-rendered and no archive download or TEST data was used. `frozen_manifest.json` retains the original label paths, asset keys and hashes; the evaluation verifies label hashes. Track files contain exact p/q lists, source depth, GT projection, second depth and visibility. Results contain track indices, every window and arm, success lists, paired window lists, per-scene metrics, checkpoints, sources and hashes. Matched oracle and learned arms use the same track indices and RANSAC random seed; both must succeed to appear in the paired summaries. Different rotations can yield different paired lists. Unrestricted arm coverage and medians are not paired comparisons.

The body-origin reference is `R_wb0.T @ (p_wb1-p_wb0)`. A solved camera translation gives body displacement `R_bc @ (-R21.T @ t21) - (R_wb0.T @ R_wb1 @ r_bc - r_bc)`. Pose-derived exact translation closes that identity for each window, with max closure recorded in the results. Both rotation arms use ground-truth body rotation for the lever arm; oracle visibility also uses ground truth, so the gyro arm is not an end-to-end gyro-only estimator. The earlier `stage3_depth_translation_geometry` reference incorrectly subtracted the lever arm a second time; its errors are not comparable.

The existing direct-translation predictions are available for only the 20 warehouse `s3v3va-wa-9300313` pairs. We compare their stored body-origin predictions against the corrected reference here; the direct model was selected on validation data containing this flight. Paired direct summaries use exactly the listed geometry-success windows. It is not an eight-flight direct comparator.

Expanded regression: exact versus learned on the same successful tracks gives 94 GT-rotation pairs, median endpoint 0.0664 vs 0.1255 m and median direction 5.20 vs 5.27 degrees; gyro gives 95 pairs, 0.0895 vs 0.1524 m and 7.74 vs 8.67 degrees. Unrestricted learned coverage is 102/160 for both rotations. Max lever-arm closure is 1.03e-15 m. Results are a selected, small validation diagnostic and not trajectory or deployment metrics.

Run bootstrap or expanded now:

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage3_depth_geometry_eval/evaluate.py --stage expanded
```

For a completed full checkpoint use `--stage full`. For a detached wait, use:

```bash
setsid /data/backups/rganapa/Sebastian/venv-teacher/bin/python -u research/stage3_depth_geometry_eval/evaluate.py --stage full --wait-full-detached > research/stage3_depth_geometry_eval/full_wait.log 2>&1 < /dev/null &
```

The wait requires a detached session, the full checkpoint and complete training status; it never starts training or rendering. A waiter was launched with PID in `full_wait.pid`. To use another model, supply `--checkpoint PATH --adapter PATH`; the adapter exports `load(checkpoint) -> (model, provenance)` and `predict(model, uint8_gray, K) -> HxW optical-axis meters`. If provenance supplies a stage2 `manifest_sha256`, it is checked against the specified stage manifest. Otherwise the operator must establish asset disjointness before interpreting results. Adapter results use the selected stage's results filename; preserve previous outputs before running a different model under the same stage.
