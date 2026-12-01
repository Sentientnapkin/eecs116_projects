# Matched displacement information analysis

The epoch-74 prediction contains measurable offline information beyond the production post-vision estimate, but this result does not establish an improvement to filter ATE. A fixed combination fitted on separate scene assets reduced held-out endpoint error. Ground-truth-based diagnostic selection, offline smoothing, and these fitted combinations are not deployable filter updates.

## Protocol

Replayed the exact shipped `snace_vsc.wasm` (SHA-256 `3f6ba021c3d89992d279606cdf6ad7980bb9535b6b9cf25109dadaa0864714ae`) on both existing frozen local panels, 48/48 complete, with A2 and production clone policy enabled; mean unaligned ATE is 0.563 m on these panels. Matched all 22,896 available pinned epoch-74 predictions: 11,472 K5 and 11,424 K10. K10 windows overlap at 0.25 s stride. The production estimate is the post-frame output; its second endpoint includes the visual update, so this is not the pre-update prior. Constant velocity is production output velocity at the first exposure multiplied by duration. Ground truth supplies targets and evaluation-only diagnostic orientation, speed and motion bins.

TUM outputs are camera poses; relative output displacement is converted into the anchor body frame using each episode's `T_imu_cam`. Every studied camera lever arm is zero, asserted by the script. Predicted timestamps, cached label timestamps, and TUM exposures match to 1 ns. Despite `episode.json` describing camera pose, the ground-truth CSV orientation acts as body pose: the body-frame formula reproduces the cached body target, and cached camera-frame labels use the extrinsic rotation. Some ground-truth pose samples differ from exposures by up to 2.5 ms; cached targets use nearest pose samples, so these are not exact exposure ground truth. Reconstructed targets differ by less than 2 cm (including tie handling). Exact-displacement oracle claims must include this limitation.

For translation-off parity, the existing instrumented control on flight `s3v3va-fo-9300553` exactly matches all 1,200 production TUM rows and eight columns at printed precision. This is a one-flight check, not all-flight instrumentation parity. No production source or model was changed.

## Results

| Horizon | Pooled post-vision mean / median | Network mean / median | Constant velocity mean / median | GT-anchor-attitude diagnostic mean |
|---|---:|---:|---:|---:|
| K5 | 0.0610 / 0.0454 m | 0.0671 / 0.0577 m | 0.0576 / 0.0466 m | 0.0621 m |
| K10 | 0.0917 / 0.0704 m | 0.1350 / 0.1123 m | 0.1831 / 0.1478 m | 0.0942 m |

Per-body-axis RMSE is `[0.0562, 0.0519, 0.0328]` m for K5 production vs `[0.0523, 0.0468, 0.0419]` for network; K10 production `[0.0806, 0.0748, 0.0470]` vs network `[0.1076, 0.0989, 0.0893]`. Full signed bias, covariance, relative error and bins are in `receipt.json`. K5 network has lower perpendicular-to-motion RMSE (0.0542 vs 0.0634 m) but higher along-motion RMSE (0.0612 vs 0.0540 m). Gravity-aligned vertical RMSE is 0.0414 vs 0.0317 m; horizontal RMSE is 0.0704 vs 0.0770 m. At K10 production wins all four directions. Per-axis network/production residual correlations are K5 `[0.042, 0.053, 0.012]`, K10 `[0.069, 0.062, 0.026]`. Lag-one correlation at the 0.25 s stride is network 0.523 / 0.554 and production 0.029 / 0.522, for K5 / K10 respectively; overlap accounts for part of K10 correlation.

The worst decile by *ground-truth production error* has mean K5 network error 0.072 m versus production 0.188 m; K10 0.150 versus 0.265 m. This condition is retrospective and is not a causal gate. Pooled K5 production/network mean error is forest 0.0732/0.0697, room 0.0444/0.0620, warehouse 0.0655/0.0696 m; K10 is 0.1104/0.1364, 0.0667/0.1272, 0.0980/0.1415 m respectively. Network error rises strongly at high true speed, and highest-decile mean gyro magnitude gives K5 production/network 0.0549/0.0804 m. The receipt also bins specific-force magnitude, which is not gravity-subtracted acceleration.

For combination fitting, partition by `catalog:scene` into nine development and eight held-out scene assets by fixed SHA-256 ordering; both original panels are diagnostic, not untouched confirmation data. Fits minimize squared vector error on development rows, and evaluation uses the held-out assets. The scalar fit is `post + w*(network-post)`; the matrix fit uses an intercept and full 3×3 matrix on the same difference. No evaluation target enters either fitted model.

| Horizon | Held-out production | Held-out network | Held-out scalar | Held-out matrix | Scalar weight |
|---|---:|---:|---:|---:|---:|
| K5 | 0.0590 m | 0.0672 m | 0.0480 m | 0.0474 m | 0.534 |
| K10 | 0.0882 m | 0.1369 m | 0.0794 m | 0.0792 m | 0.338 |

Over 11,424 matched K10 intervals, composing two direct K5 predictions with the production-estimated inter-anchor orientation yields mean error 0.1175 m versus 0.1350 m for direct K10. Their residual correlations by axis are `[0.655, 0.699, 0.647]`; direct-versus-composed predictions differ by 0.0995 m on average. This is evidence of substantial shared information, not proof that either model is merely a velocity predictor. Composition uses two inferences, and neither has been tested in downstream fusion here.

## Limits and reproduction

No matched pre-vision state, independent IMU propagation, or integrated A2 estimate was emitted by the uninstrumented production binary. Thus the separate contribution beyond A2 or a same-prior IMU propagation remains unresolved; the production state already uses A2. Blur, warp validity, tracked feature geometry, and input ablations were not measured. No new inference, training, confirmation cohort, fuel profiling, or deployable filter update was performed. The offline errors include overlapping windows and the split has only 17 scene assets; uncertainty and asset generalization need further assessment. Frame outputs can include other production operations, and no claim is made about individual visual-update contribution.

Reproduce with the teacher environment:

```sh
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/next/information/run_baseline.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/next/information/analyze.py
```

`pool/` contains links to the 48 existing development archives. `matched.npz` holds each matched interval and `receipt.json` the split assignments and all measured results. `runs/production-3f6ba021/scores.json` and flight logs contain raw replay outputs. The first replay was launched detached with a three-hour timeout and four workers; it completed in 91 seconds. Future causal experiments should use the oracle-fusion workstream's audited same-prior interface, measure independent A2 and propagation, and test whether these offline gains survive filter feedback and realistic correlated noise.
