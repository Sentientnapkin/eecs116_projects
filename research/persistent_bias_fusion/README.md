# Persistent measurement-bias diagnostic

**Do not promote or run the 24+24 panel on this evidence.** A 3D constant per-flight bias state with its full filter cross-covariance worsened all three frozen-panel learned-factor trajectories. Perfect and matched-model noisy oracles improved the equal-flight mean, but both regressed the warehouse. The changed state layout also changes the no-factor baseline materially, for a cause not established here. This is a bounded research-only source transformation; no production source, training, network inference, TEST, or server access is involved.

## Model and calibration

For event k, the model is `z_k = R_a^T (p_k - p_a) + mu + b + v_k`, `b_{k+1} = b_k`, `b_0 ~ N(0, B I)`, and `v_k ~ N(0, W I)`. `mu`, B and W are computed only from the 512 model's disjoint CAL24 residuals, after verifying row indices, timestamps, and endpoint pairs. Isotropic random-intercept method of moments uses `W = mean_axis(mean_flight(sample_var_time(residual)))`, `B = max(0, mean_axis(sample_var_flight(flight_mean)) - W/119)`. This yields `mu = [0.015024, -0.001539, -0.018490] m`, `sqrt(B) = 0.03544 m`, `sqrt(W) = 0.14531 m`; details and input hashes are in `results.json`. The correction `W/119` assumes independent within-flight residuals and is only approximate: the observed residuals are serially correlated, and their sample flight means combine persistent errors with low-frequency effects. This candidate does not model remaining temporal correlation, orientation-dependent bias, cross-axis covariance, or correlation with image/IMU data used by the estimator.

The state has three bias coordinates and three zero padding coordinates, so core size stays a multiple of six. The residual subtracts the fitted mean and estimated bias, the Jacobian includes identity in the bias coordinates, and ordinary EKF updates and propagation retain all pose/bias cross-covariances. Bias is injected after *every* successful filter update, including visual updates. The prior is initialized/reset with the filter; the bias itself is constant within a flight. No ground truth enters the learned or control arms. Exact and synthetic-noise oracle headers use target labels solely as explicitly offline diagnostic observations.

A relative displacement factor is invariant to global translation and global yaw; the synthetic script explicitly checks both null directions. Bias and velocity/relative-motion errors are partially confounded: repeated measurements alone cannot uniquely distinguish a constant body-coordinate displacement error from systematic motion error without independent visual/IMU constraints, excitation, and the bias prior. Thus the learned bias is not an identified physical sensor bias. The prior and independence assumptions govern how shared error is assigned.

## Checks and paired results

`synthetic.py` uses 20,000 independent realizations of a matched linear nine-state Gaussian model with 30 events and complete joint covariance. Mean NIS is 3.0006 (expected 3), mean NEES is 8.9855 (expected 9), and global translation information and yaw Jacobian null residuals are zero to displayed precision. These tests do not prove consistency of the nonlinear estimator, its implementation, or sensor independence.

Each arm uses 119 exact `(k-10,k)` observations, identical clone policy, no skips or filled samples, and the same added-state backend. Fresh controls compile with updates disabled. The exact oracle observes truth but retains the CAL24 debiasing and covariance; the noisy oracle adds the fitted mean, one seeded per-flight Gaussian bias, and independent Gaussian event noise sampled from the fitted model. The latter is a **single noise realization per flight**, not a robust power study. No parameters or noise seed were selected using panel results. NIS is pre-update, ungated, with three degrees of freedom; control NIS is counterfactual and omitted.

| Flight | Control ATE | Exact ATE | Noisy ATE | Learned ATE | Learned mean NIS |
|---|---:|---:|---:|---:|---:|
| Forest | 0.71962 | 0.43300 | 0.45956 | 0.81345 | 2.076 |
| Room | 0.39620 | 0.37496 | 0.27589 | 0.65661 | 3.072 |
| Warehouse | 0.35165 | 0.40547 | 0.48963 | 0.51831 | 1.617 |
| Equal-flight mean | 0.48916 | 0.40448 | 0.40836 | 0.66279 | 2.255 |

The exact and noisy oracles each improve two flights and the mean but worsen the warehouse by 0.054 and 0.138 m respectively. The learned factor improves 0/3 scenes: its increases over control are 0.094, 0.260, and 0.167 m. Heterogeneous NIS is consistent with mismatch but does not identify its cause. The predeclared condition of improvements in more than one of three scenes is not met; no larger experiment is justified by this candidate.

The previous 18-core no-factor panel ATE was 0.65253/0.36781/0.32948 m, unlike this experiment's fresh 24-core control of 0.71962/0.39620/0.35165 m. Pair comparisons above therefore use only the fresh control. A state-layout/compute-dependent numerical or policy effect is plausible but unproven; this discrepancy limits comparisons to prior methods and merits investigation before any deployment claim. All four arms here use the same state layout and instrumentation.

## Cost and reproduction

For `D` active states the additional six rows/columns change covariance storage by `12D+36` doubles (e.g. D=66 to 72: 828 doubles, about 6.5 KiB); the existing dense covariance operations scale approximately as D², so at that size a rough upper-order factor is `(72/66)^2 = 1.19`. Actual cost depends on sparse Jacobians and scheduling. The diagnostic NIS code itself performs dense nested loops for each event and is included in all four arms; fuel excludes neural inference and is not a production cost estimate. Actual peak/median/p95 fuel is recorded in each linked score JSON.

Run `/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/persistent_bias_fusion/synthetic.py` then `.../bin/python research/persistent_bias_fusion/run.py`. The latter resumes completed arms and verifies CAL24/prediction hashes; deleting results or artifacts to rerun is not required. It writes generated sources and oracle diagnostic tables under `artifacts/` only.
