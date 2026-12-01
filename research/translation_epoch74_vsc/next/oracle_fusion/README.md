# Matched K5 oracle-fusion pilot

Production source is SHA-pinned by the existing fusion build script; A2, visual frontend and adaptive cloning remain enabled. Off, exact GT, independently Gaussian-noised GT, and epoch-74 arms use the same 239 nonoverlapping K5 candidate windows, current endpoint before vision, matching older retained clone only, gate 11.345, and isotropic factor sigma 0.08 m. No zero covariance. Exact and synthetic labels are offline GT and not deployable. The independent noise seed is 741; per-axis sigma is 0.065/sqrt(3) = 0.03753 m. This is moderately noisy but somewhat *less* noisy than the CAL24 network residual (axis standard deviations 0.0548/0.0489/0.0421 m), so it must not be called a covariance-matched model. The 0.08 m update sigma is conservative relative to CAL24 marginal residuals but does not handle shared estimator input correlation. CAL24 calibration is disjoint from the VAL pilot; `calibrate_k5.py` saves its descriptive covariance and bias without tuning on VAL.

| Scene / flight | Off ATE m | Exact | Noisy | Learned | Off eligible / 239 | Factor accepted (exact / noisy / learned) |
|---|---:|---:|---:|---:|---:|---:|
| forest 9300485 | 0.303 | 0.494 | 0.465 | 0.492 | 41 | 41 / 41 / 41 |
| room 9300030 | 0.143 | 0.148 | 0.211 | 0.156 | 60 | 60 / 60 / 60 |
| warehouse 9300313 | 1.962 | 2.215 | 0.714 | 1.643 | 43 | 42 / 41 / 42 |

Candidate schedules are identical; eligibility is state-dependent because the unchanged adaptive clone policy can change after updates, as the warehouse demonstrates. Remaining candidates lacked exact retained clone; none were innovation rejected or had timestamp mismatches. Nonoverlap is relative to the common candidate schedule, even where no clone survived. Runs contain per-event statuses and checksums. This small scene-stratified development pilot is not independent confirmation or evidence for deployment. An exact oracle can worsen trajectory under this correlated filter; a particularly large random-noise response in the warehouse motivates matched-prior and magnitude-matched random controls. No noisy gain is attributable to useful learned information here. First resolve clone-driven eligibility and update sensitivity, including orientation, cross-covariances, posterior PSD and matched-prior perturbations, before broader calibration or model optimization. The sparse exported grid leaves 75–83% missing anchors; it does not test arbitrary retained-clone scheduling or K10. On-demand preprocessing was not implemented. Only one noise realization was used.

The bridge Jacobian is for `h=R_a^T(p_b-p_a)` with production's right-multiplicative clone attitude error. `check_jacobian.py` checks central finite differences (maximum 5.6e-10) and infinitesimal global-translation/yaw gauges (1.18e-15) across 100 synthetic states. This is a measurement Jacobian/gauge check, not an end-to-end covariance PSD or NEES validation. Prediction endpoints match cached exposure times within 1e-10 s and runtime endpoints within 1e-9 s; GT body-origin targets are used directly. All three cached camera-to-body translations are zero and `run.py` now asserts this. Separate coordinate audit by the companion information analysis found ground-truth body orientations reproduce cached body targets; camera targets are related through camera/body rotation. Exact clone equality is enforced in the bridge. Off arms retain identical source modifications and update schedule but make no factor updates; score includes filter execution only, not model inference or input preprocessing.

Reproduce from repo root with `/data/backups/rganapa/Sebastian/venv-teacher/bin/python`:

```
python research/translation_epoch74_vsc/next/oracle_fusion/calibrate_k5.py
python research/translation_epoch74_vsc/next/oracle_fusion/check_jacobian.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/translation_epoch74_vsc/next/oracle_fusion/run.py --flight s3v3va-fo-9300485
# Repeat with s3v3va-ro-9300030 and s3v3va-wa-9300313.
```

The first run was produced before the equivalent zero-lever-arm assertion was added; all three corresponding cache transforms were independently checked to be exactly zero. The WASM builds emitted clock-skew warnings from the filesystem; builds and all playback runs completed successfully. Scores are unaligned full-flight ATE and are host-injected diagnostics, not a fuel or deployment estimate.
