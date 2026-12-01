# Warehouse perturbation audit: sparse pilot schedule

This is a repeated full-flight diagnostic on the previously inspected warehouse development flight `s3v3va-wa-9300313`. It reproduces the pilot's fixed nonoverlapping endpoints 5, 10, ..., 1195 (239 candidates), exact retained-clone requirement, pre-vision placement, A2 and adaptive clone policy, innovation gate 11.345, and isotropic factor standard deviation 0.08 m. It is **not** the dense, actual-clone-driven schedule. Translation changes subsequent frontend and clone history; candidates are paired but accepted events need not be. No forced acceptance or fixed-history claims apply.

| Arm | Full-flight unaligned ATE (m) | Accepted / eligible events |
|---|---:|---:|
| Off | 1.961568 | 43 eligible |
| GT label (approximate oracle) | 2.214738 | 42 |
| Epoch-74 | 1.642586 | 42 |
| Independent noise, seeds 741–746 | 0.704096, 1.592151, 1.401121, 1.042372, 0.998500, 1.101385 | 41–43 each |
| AR(1) noise, seeds 741–746 | 0.837399, 1.347334, 2.085451, 1.025560, 1.669387, 1.010364 | 41–43 each |

Independent-noise median is 1.0719 m (range 0.7041–1.5922); correlated-noise median 1.1864 m (range 0.8374–2.0855). All six independent trials and four of six correlated trials beat learned on this flight; five of six correlated trials beat off. This establishes substantial perturbation sensitivity, not a population-level performance estimate or attribution of learned information. The earlier 0.714 result was a single realization of a different, smaller isotropic noise distribution; seed 741 here happens to yield 0.704 with full covariance and is not an exact rerun of its noise values. Exact GT labels use the old cache's timestamp approximation, not interpolated exposure truth.

Noise is added to the cached GT body displacement. Marginal covariance is the full empirical CAL24 K5 residual covariance from `../../next/oracle_fusion/cal24_k5.json`; noise is zero mean (no fitted bias). Independent noise is Gaussian. AR(1) uses the pooled, centered scalar lag-one correlation 0.548216 from 5,712 adjacent nonoverlapping CAL24 pairs, with stationary full-covariance innovations; it does not reproduce the full matrix-valued autocorrelation or per-flight variability. The factor covariance remains isotropic 0.08² m² in every update arm, matching the original pilot; the anisotropic covariance describes the injected noise, not the filter factor. Calibration is disjoint from the VAL flight. Rejected/missing events and every candidate status are in `runs/s3v3va-wa-9300313/result.json`; state feedback changes anchor retention. Every seed's WASM digest differs, and clean rebuilds guard against clock skew. All events had matching endpoint timestamps and no gate rejection. No single-update attribution, covariance-only repeated playback, sign-reversed or magnitude-matched repeated arm, frozen observation history, or dense-schedule stochastic sweep was performed here; matched-prior shadow work is separate.

Reproduce from repository root (detached job used one worker, one build thread, 1800 s timeout):

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 1800 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_cycle/perturbations/run.py
```

`run.py --seeds 741,742,...` permits a frozen alternative list. Results are incremental and the log is `run.log`. WASM builds report filesystem clock skew and an existing compiler warning; clean builds and all 15 replays completed.
