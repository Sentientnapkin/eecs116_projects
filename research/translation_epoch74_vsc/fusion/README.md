# Epoch 74 relative translation integration

This is an isolated diagnostic based on production `snace_vsc/solution.c` SHA-256 `a2c98f98258878b33ec79cfcc3011b9458c9d4155b409f7e676e9757ba2f6bfc`. The build script preserves production frontend, A2, and adaptive clone policy. It injects the bridge into a private generated source. A queued translation is applied after IMU propagation but before vision can marginalize the older endpoint. The innovation is the predicted older-body-axis displacement `R_start^T (p_end - p_start)`. A unique, exactly timestamp-matched retained clone is required; missing or already marginalized clones are skipped, not substituted. The endpoint timestamp must match exactly. The host enforces monotonic timestamps and validates the measurement frame.

The initial isotropic covariance is `0.35^2 I` m² and the 3D chi-square innovation gate is 11.345. This is an uncalibrated heuristic, not a learned uncertainty. Adjacent K5 candidates overlap in image content; the playback accepts an interval only if it does not overlap a previously attempted matched interval. Predictions share image and IMU information with the estimator, so independence is an approximation even with non-overlap. No validation-dependent fitting is performed.

Build and smoke from the repository root:

```sh
python research/translation_epoch74_vsc/fusion/build.py research/translation_epoch74_vsc/fusion/build --base snace_vsc
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/fusion/smoke.py research/translation_epoch74_vsc/fusion/build/out/solution.wasm
```

Evaluate one frozen VAL flight, one worker, using the epoch 74 causal export:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 1800 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/fusion/playback.py --predictions research/translation_epoch74_vsc/evaluation/original24_predictions.json --flight s3v3va-fo-9300553
```

The paired control uses the same production policy and generated source, without measurement updates. Cached playback includes filter fuel only; it does not include inference or preprocessing. Output contains event statuses (2 accepted, 3 gate rejected, 4 missing clone, 5 missed endpoint). Model output is embedded for offline diagnostics, not a deployable measurement source.

`epoch74_handoff.h` supplies a native API handoff from already prepared normalized input tensors to the bridge, including de-normalizing displacement into metres. Link it with `inference/epoch74.c`, libm, and `-ffp-contract=off`. Exact causal image/IMU preprocessing and scheduler integration remain the caller's responsibility; this header does not implement an on-module frontend or prove end-to-end fuel compliance. The inference workspace is singleton and not reentrant.

The first paired run on `s3v3va-fo-9300553` produced full ATE 0.4283 m for control and 0.5315 m for fusion (difference +0.1032 m). Of 239 candidate events, 41 were accepted and 198 had no retained exact start clone; no innovation was rejected. This single-flight result does not establish a general accuracy effect. Full results and module hashes are in `runs/s3v3va-fo-9300553/result.json`.
