# K5 incremental information analysis

The held-out, offline constant-velocity (CV) baseline outperforms the production output on pooled K5 mean endpoint error, and combining CV with production is stronger than combining the network with production. However, adding network predictions to both still improves the offline combination. These are displacement predictions evaluated against cached nearest-sample labels; none is an estimator update or evidence of improved trajectory ATE.

The source matched data and the exact same scene-asset split are `../../next/information/{matched.npz,receipt.json}`. Fits minimize squared vector error on nine development assets and evaluation uses 5,258 windows from eight held-out assets. The original panels have been previously inspected, so this is not independent confirmation. Linear scalar combinations are constrained to sum to one; matrix fits add an intercept and full 3×3 matrices on prediction differences. The test split contains warehouse and room assets but no forest assets. Whole-window CV uses anchor post-frame output velocity, while production uses post-frame outputs at both endpoints: they share history but have different available information at the endpoint.

| Held-out K5 prediction | Mean endpoint error (m) | Median (m) | Vector RMSE (m) |
|---|---:|---:|---:|
| Post-frame production | 0.05903 | 0.04491 | 0.07793 |
| CV | 0.05383 | 0.04357 | 0.06791 |
| Network | 0.06719 | 0.05791 | 0.08121 |
| Production + CV, scalar / matrix | 0.04244 / 0.04206 | 0.03651 / 0.03637 | 0.05160 / 0.05101 |
| Network + CV, scalar / matrix | 0.04450 / 0.04407 | 0.03828 / 0.03766 | 0.05286 / 0.05244 |
| Production + network, scalar / matrix | 0.04804 / 0.04743 | 0.04176 / 0.04093 | 0.05702 / 0.05650 |
| Production + network + CV, scalar / matrix | 0.03756 / 0.03702 | 0.03281 / 0.03215 | 0.04419 / 0.04362 |

Fitted scalar weights for the three-way combination are 0.292 production, 0.321 network, and 0.387 CV. CV is better on 51.75% of held-out windows, so its pooled mean advantage does not mean it wins consistently. On all previously inspected assets CV is better in 58.1% of forest windows and 60.0% of warehouse windows, but only 32.5% of room windows; per-asset figures and error distributions are in the receipt. These comparisons do not isolate the effect of vision: post-frame outputs also incorporate propagation, A2, and other operations, and independently initialized CV does not use the same endpoint prior. The discrepancy may involve production correction or extrapolation errors, but the present data cannot identify a cause.

The receipt gives full 3×3 cross-axis residual covariance for each ordered predictor pair, plus 3×3 lagged covariance for lags 1, 2, 4, and 8 nonoverlapping 0.25-second K5 windows within each flight. Each residual is in its own anchor body axes, so these lag matrices are not expressed in a common fixed frame. Window-level samples are correlated; the eight held-out scene assets are the relevant generalization units.

Frame audit: the source analysis checks timestamps against exposures to 1 ns and uses the anchor camera-to-body rotation for camera-frame output velocity. The local filter source describes output twist in current camera axes (`../../fusion/build/solution.c`, around line 41258); its translation is rotated by `R_bc` and multiplied by the exact endpoint interval. The studied camera lever arms are zero. Ground-truth labels use nearest samples that may differ from exposures by up to 2.5 ms. The source reports one-flight translation-off parity at printed TUM precision, not parity for new instrumentation.

No pre/post-vision same-prior capture, integrated A2, or independently propagated IMU trajectory is present in this data. Therefore neither the causal contribution of vision nor whether the network adds beyond A2 can be determined here. The network adds beyond CV and post-frame output only in the reported offline fit. Blur, visual feature geometry and warp-validity features are unavailable; no reliability gate was fitted. Shadow instrumentation is being coordinated separately.

Reproduce without replay or model inference (one BLAS thread):

```sh
cd research/translation_epoch74_vsc/k5_cycle/information
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python analyze_extended.py
```

The script creates `extended_receipt.json`, including model coefficients, per-asset test results, all cross-covariances, and lag pair counts.
