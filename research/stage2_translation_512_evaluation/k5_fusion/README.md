# 512 K5 cached-fusion diagnostic

Frozen three-flight VAL panel, local cached predictions only. Clone every 5 frames, maximum 8 clones; same-policy no-measurement control, one K5 displacement factor at a time, and perfect K5 GT label factor. All use identical clone policy, and model and oracle use identical schedule and isotropic covariance. Covariance was fixed before looking at these panel ATEs using only CAL24: uncentered per-component residual RMS sigma = 0.0685853604 m (5,736 pairs, 24 flights); no bias correction. The K5 predictor checkpoint is `69ffceb359c933d353aa9f888e16e0ae1b90bf87fdcb2d6007a6f85678181cce`.

ATE (m), full trajectory:

| Flight | Control | Every-5 model | Every-5 GT | Every-10 model | Every-10 GT |
|---|---:|---:|---:|---:|---:|
| forest 9300553 | 0.4483 | 0.8242 | 0.5935 | 0.5870 | 0.3999 |
| room 9300205 | 1.1095 | 0.3692 | 0.2602 | 0.3470 | 0.2202 |
| warehouse h9500095 | 0.5759 | 0.8616 | 0.5276 | 0.6916 | 0.5151 |

Every-5 schedule used 239 exact pairs per flight, `(k-5,k)` for k=5,...,1195; every-10 thinning used 119 for k=10,...,1190. All arms logged the exact expected pair sequence with zero missing-clone/prediction skips. Control values were identical across schedules. 11,448 original24 K5/K10 pairs matched the frozen reference on exact pair, frame/cache indices, timestamps, and causal input SHA-256 with zero mismatches. Labels are joined by exact frame pair and timestamps offline; the oracle header is local target-only and is not an inference input.

Neighboring K5 target intervals do not overlap, but residuals are correlated: on CAL24 adjacent factor correlations are 0.587/0.631/0.545 by component. The fixed every-10 thinning comparison was selected on that CAL24 evidence before panel outcomes; its correlations are still 0.381/0.461/0.330. Neither experiment models temporal covariance. Perfect GT exposes meaningful headroom in room, but every-5 GT worsens forest under this backend and covariance; every-10 GT helps all three. Model factors improve room but worsen both other flights at both cadences. Do not proceed to deployable every-5 inference on this evidence; investigate backend/correlation and generalization first. The panel is too small for a general performance claim. Prior K10 runs use clone-every-10 and sigma 0.35, so their ATE cannot isolate horizon alone.

`run.py` and `run_sparse.py` reproduce the settings and enforce pair checks. `artifacts/status.json` and `artifacts_sparse/status.json` provide individual results, pair hashes, prediction/checkpoint hashes and paths. The WASM fuel is filter-only and excludes neural inference; there was no production edit, TEST access, or server evaluation.
