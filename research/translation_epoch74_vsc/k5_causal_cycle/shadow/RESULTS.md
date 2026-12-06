# Matched-prior shadow measurements

Translation-off frozen playback, depth disabled, with production A2 and clone-driven schedule. At each chosen endpoint save the entire estimator prior and replay each factor, restoring state and covariance between arms and before continuing playback. Placement 0 is immediately before vision; placement 1 is immediately after vision and before remaining NET_SLICE work. Measurement variance is 0.0064 m² per axis, gate 11.345. Arm 0 oracle interpolated GT body displacement; 1 CNN; 2 zero innovation; 3 anchor-time post-vision velocity × elapsed time transformed by the current estimated anchor rotation (a dependent diagnostic, not an independent sensor); 4 and 5 fixed opposite directions with magnitude equal to CNN innovation. The latter are two deterministic perturbations, not random sampling. All 4 × 6 × 2 updates per flight were accepted. Frame samples: room 101,405,701,1005; warehouse 101,401,701,1001; forest 105,405,705,1005. All scheduled candidates had anchors at both placements: 150 room, 196 warehouse, 198 forest.

The shadow replay exactly matched translation-off full ATE: room 0.14333814301215608 m; warehouse 1.9615684488687928 m; forest 0.3028446530857697 m. The program's `MATCH_EVENT` counts are inapplicable to this `SH_EVENT` instrumentation; use analysis records.

Mean of four post-vision samples, metres:

| Flight | Prior relative | CNN relative | Oracle relative | CV relative | Prior current error | CNN current error | Oracle current error | CNN anchor before → after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Room | .0208 | .0169 | .0188 | .0201 | .1611 | .1402 | .1529 | .1486 → .1316 |
| Warehouse | .0291 | .0273 | .0275 | .0296 | 1.6057 | 1.6078 | 1.6012 | 1.6056 → 1.6073 |
| Forest | .0277 | .0276 | .0271 | .0287 | .2825 | .2792 | .2798 | .2592 → .2571 |

Current and anchor error move together; relative improvement did not guarantee an immediate absolute gain (warehouse CNN). This is four hand-spaced updates per flight, not a trajectory or statistical conclusion. Pre-vision numbers and per-arm velocity, attitude, state corrections, NIS, block gains and covariance contraction are in the machine-readable analysis files. GT position and attitude are transformed from the benchmark's initial-camera frame into the estimator's internal world frame using the current R0 and body-camera rotation; GT velocity uses central frame-time differences. The relative error compares truth-anchor-body displacement to estimated-anchor-body displacement, so anchor attitude error contributes. Bias corrections are recorded, but bias truth is unavailable.

A separate higher-precision audit sampled two actual flight updates per placement. Oracle posterior matrices matched P−KHP within 9.90e-13 maximum absolute entry; minimum symmetric posterior eigenvalue across the 12 matrices was −3.71e-17, consistent with numerical roundoff. This verifies the actual matrix update on these samples; it does **not** validate the attitude-error reset Jacobian after nominal injection. The measured P−KHP identity means no nontrivial reset transform is visible in these post-update covariance matrices. The compact four-sample matrices use five significant digits and cannot be used for a PSD conclusion; the separate `_audit.json` records use 12. Neither sample covers all updates or tests subsequent propagation. Zero innovation still contracts covariance despite no nominal correction.

Reproduce from repository root using each of `s3v3va-ro-9300030`, `s3v3va-wa-9300313`, and `s3v3va-fo-9300485`:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/shadow/pilot.py --flight FLIGHT --schedule
# Find the newest stderr.txt under shadow/runs/FLIGHT-schedule/scores/ and then:
OPENBLAS_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python research/translation_epoch74_vsc/k5_causal_cycle/shadow/analyze.py PATH_TO_STDERR
# Add --audit to pilot.py for two higher-precision oracle covariance captures.
```

The high-precision audit's arm 3 is an older endpoint-velocity diagnostic; only its oracle covariance rows are used. Audit JSONs are saved separately; `analyze.py` writes the `_analysis.json` name, so rename it when reproducing audits. All retained final logs are below the 1 MiB stderr limit. No forked rollouts were completed, so delayed effects, reset consistency under propagation, and causally randomized innovation distributions remain unestablished.
