# K5 cheap-motion diagnostic

Existing production replay and prediction caches provide a bounded offline comparison, but not the requested same-prior operation decomposition. On 5,258 previously inspected held-out K5 windows from 22 flights and eight room/warehouse assets, mean endpoint error was 5.38 cm for anchor-velocity constant velocity (CV), 5.90 cm for post-frame production displacement, and 6.72 cm for CNN. CV won 51.7% of windows. A scalar fit trained on nine separate scene assets gave 4.24 cm for post+CV and 3.76 cm with CNN added (weights 0.292 post, 0.387 CV, 0.321 CNN). These are offline displacement fits, not causal filter updates or flight ATE; the asset split has no held-out forest, and these panels were already inspected.

Motion stratification uses training-asset quantiles, then evaluates the same fixed global fits on held-out assets. The angular measure is the norm of the window-mean gyro, not actual direction change. The accelerometer measure is the norm of the window-mean accelerometer and includes gravity, so its high tail is only a motion proxy, not a calibrated translational-acceleration estimate.

| Held-out regime | Windows | CV mean cm | Post mean cm | Post+CV cm | Post+CV+CNN cm | CV wins |
|---|---:|---:|---:|---:|---:|---:|
| Gyro norm below 0.519 | 2,780 | 4.64 | 6.31 | 4.04 | 3.70 | 61.0% |
| Gyro norm 0.519–1.082 | 1,978 | 5.69 | 5.40 | 4.20 | 3.62 | 44.1% |
| Gyro norm at least 1.082 | 500 | 8.31 | 5.62 | 5.56 | 4.62 | 30.4% |
| Accelerometer norm at least 11.003 | 409 | 10.67 | 5.99 | 6.75 | 5.36 | 17.6% |

CV is therefore not uniformly favorable: the fixed post+CV blend itself worsens the high-accelerometer subset relative to post. The CNN lowers offline mean error in each reported gyro bin even after post+CV, but this is not proof of deployable benefit: both post and CNN use endpoint information and the learned weights were chosen for window-level squared error, not accumulated trajectory drift. Selection into these bins and temporal dependence also preclude treating windows as independent trials; counts, RMSE, other bins, environments and assets appear in `receipt.json`.

The source script verifies exposure versus output/twist timestamps within 1 ns. It rotates current camera-axis twist by `R_bc` into anchor body axes and multiplies by the actual exposure interval; compared post-frame displacement is expressed in the same estimated anchor body frame. Lever arms were zero on these flights. Labels use nearest GT samples at up to 2.501 ms offset and were checked against direct GT displacements within 2 cm. The target uses GT anchor attitude while predictions use estimated attitude, so attitude error remains mixed into the comparison. CV uses anchor post-frame velocity, whereas production uses post-frame poses at both endpoints; both share prior data and post includes propagation, A2 and vision. The observed differences cannot identify whether propagation, velocity, vision, A2, or biases cause them.

The separate shadow workstream is extending existing pre/post-vision captures. The existing capture has neither independently propagated same-prior IMU-only trajectories nor integrated A2 measurements; consequently those comparisons and a causal cheap estimator modification remain uncompleted. No production code was changed. A useful next experiment is a matched-prior propagation/vision/A2 instrument with state restoration parity, including physically meaningful acceleration and direction-change bins, followed by causal trajectory evaluation of any proposed gating or output blend.

Reproduce with one BLAS thread from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/cheap_motion/analyze.py
```

The source cache and its provenance are `../../next/information/{matched.npz,receipt.json,analyze.py}`; `../../k5_cycle/information/RESULTS.md` documents the original fit and additional axis checks.
