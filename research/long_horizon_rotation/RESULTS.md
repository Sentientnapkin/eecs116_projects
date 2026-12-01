# Longer-horizon causal rotation diagnostic

**Decision:** Do not integrate this visual or bias correction. With per-flight camera calibration, essential-matrix rotation is substantially worse than the matched bias-corrected gyro on accepted image pairs; a causal, bounded, smoothed correction also increases aggregate error in both cohorts. This is one visual estimator and one deliberately simple bias filter, not proof that all long-horizon methods fail.

These are the same six public VAL audit flights (three per cohort, one per scene), a convenience sample. There are 1,308 overlapping pairs, not independent trials. All comparisons use the fixed, perfect-translation audit filter: its bias, clone rotations, and gyro products are oracle-translation-conditioned, so none of these is a deployable end-to-end result. Ground truth is used only for offline evaluation. All numbers below are pooled pair RMS degrees; the six-flight `summary.json` includes individual scene results.

| Cohort / interval | Pairs | Gyro | Chained clones | Causal bias correction | Visual / matched gyro on accepted pairs | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| Screen / 1 s | 174 | 0.630 | 0.623 | 0.640 | 1.738 / 0.601 | 92 |
| Screen / 2 s | 171 | 0.907 | 0.890 | 0.923 | 2.866 / 0.868 | 66 |
| Screen / 5 s | 162 | 1.393 | 1.368 | 1.417 | 4.436 / 1.397 | 36 |
| Screen / 10 s | 147 | 1.873 | 1.838 | 1.874 | 4.278 / 1.621 | 17 |
| Confirm / 1 s | 174 | 0.551 | 0.545 | 0.556 | 2.437 / 0.550 | 83 |
| Confirm / 2 s | 171 | 0.834 | 0.820 | 0.841 | 3.073 / 0.790 | 53 |
| Confirm / 5 s | 162 | 1.443 | 1.416 | 1.449 | 4.961 / 1.456 | 20 |
| Confirm / 10 s | 147 | 2.232 | 2.188 | 2.255 | 7.620 / 3.422 | 6 |

The chained clone column composes the filter's corrected 0.5 s clone-to-current measurements; it is **not** an actual clone kept alive for 1–10 s. They overlap the same perfect-translation-conditioned filter history as the gyro, and the small improvement is not an independent visual-only result. The separately reported `trajectory` column in `summary.json` uses pairs of emitted filter orientations, not clones. Gyro tilt/gravity-axis RMS at 1, 2, 5, and 10 s is 0.528/0.344, 0.756/0.500, 1.185/0.731, 1.602/0.972 degrees for screen, and 0.448/0.321, 0.645/0.528, 1.058/0.981, 1.508/1.645 for confirm. Full tilt/yaw decompositions for all methods and accepted subsets are in `summary.json`.

The visual acceptance gate is not a calibrated probability. At 1 s it accepts 18/58 forest, 16/58 room, and 58/58 warehouse screen pairs, versus 18/58, 8/58, and 57/58 respectively on confirm. At 5 s the counts are 1/54, 6/54, 29/54 and 0/54, 3/54, 17/54. ORB correspondence shortages, RANSAC degeneracy/OpenCV exceptions, and failures of the inlier/agreement gates are counted in the summary. This is consistent with strong scene dependence, but does not by itself distinguish low texture from repeated texture, viewpoint change, and geometric degeneracy.

## Method and limitations

For each episode we decode every 20th frame (once per second), starting at frame 20 and ending at frame 1180. Every earlier endpoint 1, 2, 5, or 10 s apart is matched to the current frame. ORB features and 0.75 ratio-tested descriptor matches feed a calibrated five-point essential-matrix RANSAC, with 1 px threshold. The two rotations are disambiguated using the *causal* gyro product. Acceptance requires at least 20 matches, 20 RANSAC inliers, 40% inliers and agreement within 10 degrees of gyro. This makes no use of ground-truth translation, position, or rotation; it estimates translation direction as a nuisance. It uses direct endpoint matches rather than the filter's existing persistent tracks, and does not estimate lines or Manhattan directions. The audited configuration enables generic edge features but leaves its optional Manhattan vertical and horizontal constraints disabled; their own standalone long-horizon output was not available from this audit. The confidence gates were chosen for this exploratory experiment, not validated or tuned on unseen scenes.

Camera intrinsics come from each episode's `sensor.yaml` (focal lengths vary substantially); the archived distortion is zero for these six. The six archives all have camera-to-body rotation `[[0,0,1],[-1,0,0],[0,-1,0]]` and zero camera translation. Essential matrices map the first camera rays to the second, so the candidate pose pair is `R_bc @ R_cam.T @ R_bc.T`. A synthetic nonplanar projection check recovered the known rotation to numerical precision. The aligned ground-truth body orientations and 0.5 s gyro products come directly from the prior audit, with its delivered IMU windows, camera timing, filter gauge, and causal bias. No GT is used in the visual estimator. See `../orientation_measurement_audit/RESULTS.md` for exact timing, interpolation, and oracle caveats.

For the correction trial, each accepted 1 s visual pair with at least 30 inliers and gyro disagreement under 5 degrees produces a right-multiplicative gyro residual per second. Each component is capped at 0.5 deg/s and filtered with gain 0.1; it is applied only to **subsequent** 1 s products. This approximates a slowly varying body-frame bias correction, without repropagating the original IMU or modifying the filter. Its output is evaluated on all pairs, including those without a visual measurement. Measurement update counts by flight appear in `summary.json`. These choices are exploratory and frame rotation within a second is ignored by the approximate correction.

Rotation error is `log(Z_gt.T @ estimate)` in the endpoint body frame. Its component parallel to endpoint true gravity is labeled yaw and the orthogonal norm tilt; this is a local error-vector decomposition rather than a separate yaw-only intervention. The visual results are reported on the exact same accepted pairs as the adjacent gyro numbers; all-pair gyro, chain, and bias correction use all eligible pairs.

## Reproduction

With the prior audit artifacts and archived flight ZIPs available, run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python research/long_horizon_rotation/diagnostic.py
OPENBLAS_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python research/long_horizon_rotation/analyze.py
```

The first command uses up to four single-threaded worker processes and saves pair measurements; the second adds causal corrected and chained-clone errors and writes `summary.json` and `pairs_with_bias.csv`. No TEST, server, or production edits were made.
