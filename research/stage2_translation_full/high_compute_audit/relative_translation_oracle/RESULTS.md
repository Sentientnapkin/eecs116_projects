# Finite relative-translation oracle clone-update smoke

## Existing implementation reused

The prior relative-translation implementation was found in the Stage 1 work, not missing: source SHA256 `8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537`, also used by the prior 3-flight pilot and 24+24 screen/confirmation. Its measurement is body-relative finite displacement

`h = R_ref.T @ (p_current - p_ref)`

with `R_ref` the body-to-filter rotation at the older endpoint. It uses the current live position state and the older retained clone position and rotation in one EKF update. Its Jacobian is `skew(h)` for the reference right rotation error, `-R_ref.T` for reference position, `+R_ref.T` for current position, and zero for current orientation. `or_upd` consumes the full joint covariance, so cross-covariance between the current pose state and reference clone is retained. The earlier 64-sample finite-difference check reported max error `6.63e-10`; the independent 256-sample synthetic check here measured `6.17e-10`. A synthetic exact-frame transform round-tripped to `8.9e-16 m`; correlated covariance changed `H P H.T` by Frobenius norm `38.80` versus a deliberately block-diagonalized covariance.

The old pilot selected the nearest retained clone to age 10, leading to ages 8/10/12 and different possible frame pairs. This isolated smoke forks that source and requires an **exact** reference clone at raw frame `k-10`; the current state is raw frame `k`. Events are scheduled at `k=10,20,...,1190` (20 Hz input, 0.5 s endpoint gap). A missing reference clone is counted as skipped. No nearest-age substitution occurs. The source copy, generator, synthetic checks, local builds, logs and score outputs are all under this folder.

The prior nearest-age relative-T branch has already completed a 24-flight screen and separate 24-flight confirmation: perfect relative-T means were 0.1587 m and 0.1698 m versus anchors 0.4500 m and 0.6364 m; white 5% means were 0.2965 m and 0.3173 m. Those were broad diagnostic oracle results, but used ages 8/10/12. This run is limited to checking a strict exact-frame rule and adding a true-tilt-plus-relative-T smoke on the three original pilot flights; it does not repeat the broad score exercise.

The live gravity-vector update is reused for true tilt: minimal gravity-direction observation, yaw remains unobserved, `OR_GRAV=0.02`, applied every 10 frames. Ground truth is used only by the local diagnostic branches.

**Frame/calibration convention:** the reused oracle table stores body/IMU world pose interpolated to each camera frame timestamp; event row `k` is raw camera frame index at 20 Hz. The GT measurement and filter state are body/IMU states (the older endpoint is a retained clone and the current endpoint is the live state), so this smoke requires no camera intrinsics or body-camera lever-arm transform. This matches the Stage 2 body-displacement label. A camera-center displacement prediction would need the calibrated extrinsic conversion and is not consumed by this branch. Ground-truth position/orientation is not available outside the local oracle instrumentation.

## Frozen smoke and gates

The three original pilot VAL episodes were reused: one forest, one room and one warehouse. Source archive bytes were not copied or downloaded; the local pool uses symlinks. Capacity gate passed (`333,383,860,224` occupied bytes plus `82,100,000,000` reserved under the `600,000,000,000` cap). The local OR=0 anchor rebuild was byte-identical to the frozen anchor at SHA256 `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`. The OR=1 inactive control matched the anchor's per-episode ATE exactly, 3/3. Every score completed with no filled states or failure rows. CPU only, one evaluation worker, no GPU, server submission, training or hidden/test evaluation.

| Episode | Anchor = inactive control | Perfect exact-frame relative-T | True tilt + perfect exact-frame relative-T |
|---|---:|---:|---:|
| Forest `s3v3va-fo-9300457` | 0.3179 m | 0.1224 m | 0.1157 m |
| Room `s3v3va-ro-9300005` | 0.2512 m | 0.6208 m | 0.0449 m |
| Warehouse `s3v3va-wa-9300305` | 0.3863 m | 0.1500 m | 0.1604 m |
| Equal-flight mean (n=3) | 0.3185 m | 0.2977 m | 0.1070 m |

All applied translation updates had exact age 10 and were accepted. The fixed schedule contains 119 candidate event frames per flight. The reference clone existed for 41 forest, 60 room, and 41 warehouse events; remaining 78/59/78 events were counted as skipped, not replaced by another pair. In the tilt+relative-T arm, 120/120 scheduled gravity updates were accepted on each episode.

## Critical schedule limitation

Although both arms use the same declared event times and exact target pair rule `(k-10,k)`, EKF feedback changes clone availability on the warehouse episode. The applied and skipped endpoint-pair lists were identical in forest (41 pairs) and room (60 pairs), but only **3 applied pairs** overlapped in warehouse; the other 38 event pairs differed between arms (41 applied in each). Therefore the aggregate tilt+relative-T versus relative-T ATE contrast is **not a clean paired causal estimate**, and the table is a correctness/smoke result only. Its small sample and heterogeneous per-flight outcomes also do not support a general accuracy claim. The pair identity receipt is recorded in `status.json`.

Before any larger factorial, export a frozen schedule from a single named baseline, instrument both arms to consume only those endpoint IDs, and report generated, applied, skipped-at-generation, and missing-at-delivery rows separately. If exact historical reference clones cannot be retained in both arms, the filter backend must be modified identically in all arms or this reference-clone-to-live-state intervention should stop. Do not reinterpret the current `OR_RT_SPAN=10` nearest-age or these smoke values as a full model's causal benefit.

## Reproduction

From the repository root:

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B research/stage2_translation_full/high_compute_audit/relative_translation_oracle/geometry_check.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B research/stage2_translation_full/high_compute_audit/relative_translation_oracle/run_smoke.py --run
```

The runner is resumable and reports progress with `--status`. It recompiles only into its own `builds/` subdirectory and evaluates exactly the three local pilot archive IDs above.
