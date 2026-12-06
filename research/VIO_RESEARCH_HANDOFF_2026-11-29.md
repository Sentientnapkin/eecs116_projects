# VIO research handoff

Snapshot taken 2026-11-28 16:27 PST / 2026-11-29 UTC. This document consolidates the repository state, experimental history, current jobs, measured results, and staged next steps discussed in the research session. It is intended to be usable by a researcher without the chat history.

## 1. Executive summary

The accessible production reference is `gslv_s3_snace6e1.wasm`, which scored **0.4443728 m mean unaligned ATE at 4,032,692 peak fuel/frame** on the 24 hidden server episodes. Its SHA-256 is `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`. The server UI reported a **1.29% claimed area**. A teammate's newer `snace_vsc` appears in the pulled server snapshot at **0.3908056 m and 3,825,629 fuel**, but its source and WASM are not in this checkout; the teammate said it will be pushed later.

The most important demonstrated result is a matched 48-flight causal oracle ceiling. With no ground-truth position injection:

| Fixed-clone measurement bundle | Screen 24 ATE | Confirm 24 ATE |
|---|---:|---:|
| Same-policy control | 0.5784 m | 0.6847 m |
| Exact 0.5 s relative translation | 0.1900 m | 0.2155 m |
| Translation + exact gravity direction/tilt | 0.1393 m | 0.0977 m |
| Translation + tilt + exact pairwise relative rotation | **0.0619 m** | **0.0540 m** |

This establishes that approximately 5–6 cm ATE is attainable under this estimator and causal schedule using accurate ongoing translation and orientation measurements. It does **not** establish that present learned measurements are accurate enough, nor that the fixed-clone research policy equals the submitted adaptive-clone policy.

The new learned relative-translation model improves standalone measurement accuracy substantially:

- 96-flight model: 0.2541 m mean endpoint error over K10/0.5 s.
- 512-flight model: **0.1865 m** K10 error and **0.0924 m** K5/0.25 s error.
- Training metric improved from 0.1905 m to **0.1394 m** because that metric averages K5 and K10.

Despite this, direct fusion is not yet beneficial. On the frozen three-flight panel, the same-policy no-measurement mean was 0.4499 m, while the 512 K10 cached-measurement update produced 0.4985 m. An AR(1)-whitened update worsened it to 0.6244 m. K5 updates helped the room but regressed forest and warehouse. Learned-measurement correlation, persistent errors, covariance interaction, and backend state coupling remain unresolved.

Depth is promising as a geometric measurement, not yet as an end-to-end solution. The 512-flight depth model reached 0.2817 masked AbsRel on its validation set. On eight validation flights, exact track-centered depth versus learned depth gave median 0.5 s translation endpoint errors of **0.066 vs 0.125 m with ground-truth rotation**, and **0.090 vs 0.152 m with gyro rotation** on matched successful windows. Exact depth therefore has real headroom, while current learned depth is useful but not yet at the translation oracle's required precision.

Fuel work has produced a real low-risk improvement. The r2 artifact is bit-exact to the frozen reference on six public 1,200-frame flights and peaks at **2,801,954 fuel** locally. A server-tested predecessor r1 achieved the same 0.444 m server ATE at **2,983,995 fuel**. No later bit-exact experiment improved on r2.

The cheap-filter direction is currently negative. The EECS 116 “Goats” filter and a new top-two-track cap save too little useful computation or discard too much visual information. A competitive approximately 1 M-fuel solution must be redesigned around the actual peak components rather than simply reducing MSCKF tracks.

## 2. Evidence labels and experimental discipline

Claims in this report use the following categories:

- **Server measured:** hidden 24-episode evaluator result supplied by the competition UI.
- **Local measured:** reproduced on named public/local episodes with saved artifacts.
- **Oracle diagnostic:** uses privileged ground truth locally and is never deployable.
- **Hypothesis:** supported interpretation that still needs an intervention test.
- **Unknown:** not measured or not authoritative in the available checkout.

No current research job opens `TEST745`, submits to the hidden server, or overwrites the accessible best artifact. The large public validation pool is development data. Small panels are diagnostics, not generalization claims.

## 3. Competition task and scoring

The task is strictly causal monocular visual-inertial odometry for simulated drone flights. The WebAssembly module receives a 20 Hz RGB camera stream and approximately 200 Hz accelerometer/gyroscope data, with calibrated camera intrinsics and camera–IMU extrinsics. Each episode is 1,200 frames / approximately 60 seconds. Hidden paths in the current server results range from roughly 26.6 to 97.5 m.

ATE is unaligned. There is no SE(3) or Sim(3) alignment before the primary score, so early origin, scale, tilt, heading, and velocity errors count. The server reports mean episode ATE with equal episode weight. Peak compute is the maximum WASM fuel used on any single frame, not average fuel.

The competition score is the largest log–log area claimed by any **one** team submission against the baseline frontier. Team frontier points remain visible, but their areas are not summed. The displayed reference rectangle is 1–24.0 billion fuel/frame and 0.001–10.6 m ATE, with values below one fuel or one millimetre clamped. The daily quota confirmed by the user is three submissions. No authoritative deadline or pretrained/external-data rule has been announced in the material available here.

The practical implication is that complementary submissions are useful for exploring the frontier, but only the best single claimed area determines the score. ATE is much more valuable than modest fuel changes over the displayed logarithmic ranges.

## 4. Current accessible baseline

### 4.1 Artifact and meaning of `snace`

Accessible server best:

- Artifact: `gslv_s3_snace6e1.wasm`
- SHA-256: `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`
- Module size: about 436 KiB.
- Server result: 0.4443728 m mean ATE, 0.4107676 m median episode ATE.
- Peak server fuel: 4,032,692; p95 3,143,395.9.
- Server Sim(3)-aligned diagnostic: 0.2488232 m.
- Server median velocity RMSE: 0.167886 m/s.
- Server median rotation RPE: 0.0121106 rad.
- Competition UI claimed area: 1.29%.

`snace` denotes the combination of the **small CNN**, adaptive clone spacing, the long-spacing setting of six, and edge constraints. The frozen source sibling is outside this repository at `/data/backups/rganapa/Sebastian/gen3/agents/anchors/base_sn.c`; build flags are at `/data/backups/rganapa/Sebastian/gen3/agents/anchors/builds/snace6e1/flags.txt`.

The accessible Git commit is `26e46304c912bee836be51d3cc5f499a7fd7a8f4`. Research created after that commit is currently uncommitted; see §18.

### 4.2 Server distribution

The 24 hidden episodes are grouped as twelve rooms, six warehouses, and six forests. Every episode has 1,200 frames. The best accessible server submission had individual ATEs from 0.120 to 1.165 m. The hardest episode was `616b85ed75c0` at 1.165 m. The result was distributed rather than dominated by one catastrophic tail.

Prior local analysis on 358 stage-3 validation flights measured mean ATE near 0.655 m for the Ze0-era build, with median 0.598 m. The worst 10% accounted for about 23% of total error. Warehouse was worst at approximately 0.83 m, forest 0.72 m, and rooms 0.47 m. Free-turn flights were worse than standard-heading flights, while hover and mid-flight starts became approximately equal after startup fixes. These numbers are from an older local configuration and must not be mixed with the fixed-clone oracle controls or current 24-flight screens.

### 4.3 Local fuel-reduced reference

`eecs116_vio/agents/exp/r2-fuelexact` is the best verified bit-exact fuel version in this checkout:

- Candidate SHA-256: `83c1957883af70b2e6b1a0b0f01a40d1b5c05b3fee0bee1fc547b48e2d6ac6fd`.
- Six public VAL flights × 1,200 frames: every pose and twist hash is identical to the frozen reference.
- Peak local fuel: **2,801,954**.
- A server-tested predecessor r1 is recorded at 0.4443728 m and 2,983,995 fuel.
- r2 has not been submitted in this research session.

The peak-frame component audit found approximately 910k fuel in the learned path, 625k detection, 238k MSCKF row construction, 386k MSCKF update, 148k image pyramid, and 18k KLT at the overall maximum. These intervals are not a complete non-overlapping decomposition, but they correctly identify the main peak coincidence.

## 5. System architecture and known estimator behavior

The system is an MSCKF-style error-state visual-inertial filter with IMU propagation, pose clones, sparse point tracking, triangulation/landmark elimination, visual updates, learned velocity anchoring, line/edge constraints, and adaptive clone scheduling in the production candidate. Research oracle experiments commonly use a fixed policy `AN_ACE=0`, `CLONE_EVERY=10`, `MAX_CLONES=8` to obtain exact pair schedules. Results from that policy must be compared only with its matched control.

The learned production prior is fused as a velocity/anchor measurement. The learned relative-translation research path instead creates a body-frame displacement constraint between retained pose clones. Its Jacobian and common-gauge invariance passed numerical checks. Clone augmentation and marginalization retain cross-covariances correctly.

One real consistency defect was found: after right-multiplicative SO(3) state injection, the covariance was not reset into the new tangent space. An isolated reset reduced weak-measurement ATE from 0.5321 to 0.4985 m at the tested covariance but did not beat the 0.4499 m control. At a highly accurate 0.02 m oracle covariance it changed 0.1499 to 0.1512 m. The defect is real, but fixing it alone does not solve learned-measurement harm and has not been promoted into production.

Important current unknowns that require a fresh source audit before implementation are the exact production feature cap, state dimension under every switch combination, and all recovery/reinitialization branches. Do not infer these from fixed-clone research builds.

## 6. Simulator and dataset

### 6.1 Dataset membership

Primary dataset: `SentientNapkin/viobench-stage3` on Hugging Face.

- Full translation membership: 9,682 training flights and 749 development-validation flights.
- The 9,682 training set comprises 9,543 stage3-v3 and 139 older compatible stage3-v1 flights.
- Separate frozen test set: 745 flights, untouched by current research.
- Every flight has 1,200 camera frames.
- Camera rate: 20 Hz; IMU rate: approximately 200 Hz.
- Environments: rooms/houses, warehouses, and forests.
- FOV is approximately 75–135°; exposure approximately 0–50 ms.
- Starts include hover and mid-flight; motion may be forward, sideways, backward, or free-turn.

The new training pipelines stream metadata and use existing grayscale caches rather than downloading all raw video. The storage policy caps this project at 600 GB with a 20 GB safety margin.

### 6.2 Privileged supervision

The renderer can provide exact optical-axis metric depth, surface normals, object IDs, and optical flow. Reprojection with depth and true poses matched renderer flow to about 0.0002 px in the simulator audit. Exact pixel-level correspondences and visibility can therefore be constructed. Depth is camera-axis Z, not Euclidean ray length.

Existing trajectories can be replayed from stored poses. Mid-exposure rerendering matched stored images at approximately 0.996 similarity, confirming mid-exposure timestamp semantics. Exposure-substep poses exist at 200 Hz.

Current limitations:

- True IMU biases are not stored directly; only approximate offline recovery is possible.
- Motion blur and brightness settings are not yet exactly reproducible during replay.
- Existing recorded poses cannot simply be replayed with a different initial velocity while preserving dynamics.
- Texture, lighting, and scene scale are not independently parameterized in the current replay path.
- Floor/ceiling semantics are not provided directly; normals and object names can support derived labels.

### 6.3 Coordinate and indexing pitfalls

- Cached image indices 0…239 correspond to raw camera frame indices multiplied by five.
- K5 is one cached-frame interval / five raw frames / 0.25 s.
- K10 is two cached-frame intervals / ten raw frames / 0.5 s.
- Intrinsics resizing uses the half-pixel rule `c' = (c + 0.5)s - 0.5`.
- `Rcum0` is a sensor-derived gyro prefix, not ground-truth rotation.
- Camera/body lever-arm corrections must respect whether the label is at the camera or body origin. The original Stage-3 geometry prototype double-subtracted the lever arm; corrected work is in `stage3_track_depth_oracle` and `stage3_depth_geometry_eval`.

## 7. Research stages completed so far

### Stage 0 — Baseline, infrastructure, and safety

Completed work:

- Frozen accessible best artifact and source hashes.
- Public development cohorts and untouched TEST745 policy.
- Separate screen, confirm, CAL24, original VAL24, depth VAL8, and model training memberships.
- Resumable detached job infrastructure, GPU locks, receipt hashes, capacity reservations, and read-only status monitor.
- Exact local WASM fuel and pose/twist hash checks.
- Simulator/depth/flow/timestamp audit.
- Server episode statistic decoding and server-twin work were started earlier; no server-twin set has yet replaced the larger public validation distribution as an authoritative tuning set.

### Stage 1 — Bottleneck and oracle attribution

Major findings:

- Removing early position error after the fact did not reduce mean ATE materially; remaining error is accumulated drift, not only startup.
- Warehouses and forests remain difficult because distant geometry weakens scale/translation observability.
- Free-turn motion exposes heading/yaw drift.
- Exact periodic velocity, relative translation, tilt, and rotation all show substantial oracle headroom.
- The 48-flight matched oracle bundle now gives the strongest current evidence: ongoing translation is the largest single measurement opportunity; tilt then relative rotation close most of the remaining gap.
- The older 120-flight near-oracle bundle reached about 0.038 m using ongoing velocity, gravity, offline-estimated bias, and orientation. It used a different baseline/protocol and should be treated as supporting evidence, not a directly matched result.

### Stage 2 — Learned translation and depth measurements

Completed:

- 96-flight relative-translation model, 200 epochs.
- 512-flight balanced scaling run, 200 epochs.
- Frozen VAL24 and CAL24 exporters with exact input hashes.
- Bootstrap and expanded depth training.
- Actual tracked-feature depth evaluation and corrected depth-to-translation solver.

Still running/queued:

- Full 9,682-flight translation data preparation, then full training.
- Full-depth render and training after shared metadata is ready.
- Automatic full-depth geometry evaluation after the full checkpoint is complete.

### Stage 3 — Measurement fusion, geometry, and consistency

Completed:

- Relative-translation clone factor and matched oracle controls.
- Covariance/Jacobian/observability audit.
- SO(3) injection covariance-reset experiment.
- CAL24 bias/covariance/correlation measurement.
- Frequency sweeps at 0.5, 1, and 2 seconds.
- K5 natural-horizon fusion experiment.
- AR(1) whitening experiment.
- Track-centered exact-depth oracle and eight-flight geometry evaluator.
- Six-flight orientation/gyro audit.

Central conclusion: measurement standalone accuracy has improved faster than the backend's ability to use repeated, correlated learned measurements. No learned translation fusion configuration has passed promotion gates yet.

## 8. Learned-model results

### 8.1 Original velocity networks

The older learned component predicts velocity rather than finite relative translation.

- `auto_727`, used behind the earlier 0.586 m server result: approximately 0.343 m/s velocity error.
- `A160ft`: approximately 0.299 m/s.
- Later large-net full-data training: 0.2964 m/s versus 0.2985 for A160ft, a negligible gain.
- Small-net retraining reached about 0.328 m/s, also only a small gain.
- Recipe and size changes were showing diminishing returns of roughly 0.002–0.003 m/s per round.

The current accessible server best uses the small CNN despite its worse standalone velocity metric. This is evidence that latency, scheduling, covariance, and estimator interaction matter more than the standalone regression number.

### 8.2 Relative-translation model

Architecture:

- 683,475 parameters.
- Inputs: paired 64×48 grayscale images, gyro-derotated image channel, validity mask, calibrated ray x/y channels, and 19 auxiliary values derived from IMU statistics, time horizon, and intrinsics.
- Targets: finite body-frame displacement at K5/0.25 s and K10/0.5 s.
- Sensor-derived gyro prefixes are used; no ground-truth pose/rotation is an inference input.
- Training uses a robust normalized regression objective and whole-flight deterministic sampling.

Results:

| Training set | Best combined validation metric | Best epoch | K10 independent export |
|---|---:|---:|---:|
| 96 flights | 0.19051 m | 86 | 0.25405 m |
| 512 flights | **0.13938 m** | 32 | **0.18651 m** |

For the 512 checkpoint, K5 endpoint error is 0.09244 m and K10 is 0.18651 m on frozen VAL24. The checkpoint SHA is `69ffceb359c933d353aa9f888e16e0ae1b90bf87fdcb2d6007a6f85678181cce`.

CAL24 K10 residual axis standard deviations are approximately 0.165, 0.152, and 0.132 m. Non-overlapping-event correlations remain roughly 0.40–0.45. K5 residual correlations are approximately 0.59, 0.63, and 0.54 at every-five delivery and remain 0.38, 0.46, and 0.33 after every-ten thinning.

### 8.3 Translation fusion results

K10 cached-prediction panel:

| Flight | Control | 96 model | 512 model |
|---|---:|---:|---:|
| Forest | 0.6525 | 0.6570 | 0.6716 |
| Room | 0.3678 | 0.3249 | 0.3425 |
| Warehouse | 0.3295 | 0.6202 | 0.4813 |
| Mean | **0.4499** | 0.5340 | 0.4985 |

The 512 model is meaningfully better than the 96 model in the warehouse but still fails the promotion gate.

K5 cached-prediction panel with clone-every-five:

| Flight | Control | Model every 5 | GT every 5 | Model every 10 | GT every 10 |
|---|---:|---:|---:|---:|---:|
| Forest | 0.4483 | 0.8242 | 0.5935 | 0.5870 | 0.3999 |
| Room | 1.1095 | 0.3692 | 0.2602 | 0.3470 | 0.2202 |
| Warehouse | 0.5759 | 0.8616 | 0.5276 | 0.6916 | 0.5151 |

The clone policy itself changes the control distribution substantially. The learned K5 factor helps the room but regresses forest and warehouse at both cadences. Cached experiments exclude neural inference fuel.

AR(1) whitening used CAL24-only `rho=0.461`, sigma 0.149 m, and a fitted bias. It worsened mean ATE to 0.6244 m. Synthetic NIS/NEES checks passed, but real-flight NIS was heterogeneous. This is negative evidence for a simple scalar AR(1) correction, not proof that all bias-state or smoother formulations are futile.

## 9. Depth results

### 9.1 Depth model

- Architecture: 227,265-parameter encoder/decoder.
- Input: one 128×96 grayscale image plus calibrated ray coordinates.
- Output: 64×48 metric log-depth.
- Labels: sharp mid-exposure optical-axis Z.
- Loss: metric log-depth plus relative-depth terms without scale alignment.

Training results:

| Stage | Train/VAL scale | Best masked VAL AbsRel | Dense all-valid AbsRel |
|---|---:|---:|---:|
| Bootstrap | 32 / 8 flights | 0.4894 | 0.5209 |
| Expanded | 512 / 8 flights | **0.2817** | 0.3199 |

On actual `snace6e1` tracked features, the expanded model measured about 0.185 AbsRel on scored strict-mask frames, but only 271/2,614 tracks (10.37%) passed the strict mask. Forest coverage was particularly poor. The apparently lower track error is selection bias and must not be reported as dense model accuracy.

### 9.2 Depth-to-translation geometry

Corrected three-flight track-centered oracle:

- Exact rendered depth + GT rotation: 39/60 solves; matched median 0.071 m.
- Learned depth + GT rotation: matched median 0.126 m.
- Exact depth + gyro: 42/60 solves; matched median 0.117 m.
- Learned depth + gyro: matched median 0.145 m.

Eight-flight expanded regression:

- GT-rotation matched pairs: exact 0.0664 m vs learned 0.1255 m median endpoint error, 94 pairs.
- Gyro matched pairs: exact 0.0895 m vs learned 0.1524 m, 95 pairs.
- Learned coverage: 102/160 windows.
- Corrected body/lever-arm identity closure: approximately `1.03e-15 m`.

These are standalone endpoint diagnostics using ground-truth visibility and, for lever-arm handling, ground-truth body rotation. They are not filter ATE or deployable inference results. The evaluation flights participated in depth validation/model selection.

## 10. Orientation findings

The six-flight paired audit exported 714 exact half-second intervals from the perfect-translation arm:

- Corrected filter clone relative rotation RMS: 0.461° total, 0.399° tilt component, 0.228° gravity-axis component.
- Bias-corrected gyro integral: 0.464° total, 0.399° tilt, 0.232° gravity-axis.
- Absolute gravity-direction mismatch: 1.017° RMS.
- World-z gauge-relative twist: 1.926° RMS.

The short-pair gyro and clone estimates are nearly identical in magnitude. A learned pairwise rotation head must beat this strong causal gyro baseline. The oracle's large gain may come from eliminating coherent long-term orientation and bias errors rather than improving already-small independent 0.5 s rotation noise.

Flight-level gravity and yaw errors correlated with perfect-translation ATE at roughly 0.82 in this six-flight sample, but the sample is too small and correlated to infer causation. The next classical test should be longer-horizon visual rotation and causal gyro-bias correction, with yaw and tilt interventions separated.

## 11. Oracle accuracy requirements

The active quality sweep uses the 24-flight screen cohort, exact tilt unless otherwise stated, and a fixed 2 mm assumed filter covariance. Injected noise and filter covariance are intentionally documented separately.

Completed screen results at this snapshot:

| Relative-translation error structure | Mean ATE |
|---|---:|
| Exact translation + tilt | 0.13934 m |
| 0.2% independent white relative error | 0.14919 m |
| 0.5% white | 0.15611 m |
| 1% white | 0.20690 m |
| 2% white | 0.34101 m |
| 5% white | 1.20187 m |
| 2% persistent per-flight scale SD | 0.19969 m |
| 5% persistent scale SD | 0.32174 m |
| 10% persistent scale SD | 0.58367 m |
| 1° per-axis persistent body-frame direction bias | 0.37357 m |
| 3° per-axis persistent direction bias | 1.03680 m |
| 5° per-axis persistent direction bias | 1.72240 m |
| 0.1° independent per-event tilt noise | 0.13063 m |

These results show exceptional sensitivity to repeated metric error, persistent direction bias, and covariance mismatch. The direction parameter is the standard deviation of each component of one fixed per-flight 3D rotation vector, so 1° per axis corresponds to approximately `sqrt(3)` degrees total-angle RMS. The 0.1° tilt arm slightly outperforming the exact-tilt arm is possible under this stochastic draw and tuned nonlinear filter; monotonicity must not be assumed until more seeds or matched covariance tests are run. Under this one seed and ideal tilt, the approximately 0.15 m boundary lies near 0.2–0.5% white relative translation error. That is far more accurate than the current learned translation model. Confirm-cohort runs for 0.2% and 0.5%, plus translation-noise arms with exact relative rotation, are queued. Lower persistent scale (0.5/1%) and direction (0.1/0.25/0.5° per axis) brackets are also queued.

**Subsequent completed quality results:** The disjoint confirm cohort gave 0.09289 m for 0.2% white translation error and 0.11494 m for 0.5%, compared with 0.09770 m exact. Thus 0.2% was below 0.15 m in both cohort means, while 0.5% missed screen but met confirm. Both use exact tilt. With exact translation and tilt, independent relative-rotation-vector component SD of 0.1°, 0.5°, 1°, and 2° gave screen means 0.07747, 0.19869, 0.63956, and 1.94804 m. With exact tilt and rotation, 0.2%, 0.5%, 1%, and 2% white translation SD gave 0.06569, 0.09406, 0.13692, and 0.25560 m on screen; 0.5% is queued for confirm. Independent tilt noise of 0.1°, 0.5°, 1°, and 2° per component gave 0.13063, 0.14981, 0.14459, and 0.15788 m; 0.5° and 1° are queued for confirm. Values use one noise realization per flight and fixed ideal-oracle covariances, and are not combined-imperfect-sensor performance. These updates supersede the earlier queue-status sentences. See `research/oracle_quality_thresholds/RESULTS.md` and `summarize.py` for current progress.

The exact full bundle itself is 0.0619/0.0540 m, so a 0.05 m mean is below the exact-oracle means in this specific fixed policy. Reaching 0.05 robustly may require a stronger backend or measurement schedule in addition to learned measurements.

## 12. Approaches attempted and current disposition

### Continue

- Full-data relative-translation training: measurement scaling from 96 to 512 flights was substantial.
- Full-depth training and task-specific depth-to-translation evaluation.
- Accurate relative translation + gravity + long-term orientation: strongest demonstrated ATE headroom.
- Longer-horizon visual rotation / gyro-bias correction.
- A backend that explicitly represents persistent learned measurement bias or uses bounded smoothing, rather than repeated independent EKF factors.
- Exact r2 fuel reductions and future peak scheduling around learned inference/detection/update coincidence.
- Expensive teacher geometry and correspondence systems for Target D, followed by distillation only if measurement quality crosses oracle-derived gates.

### Hold pending evidence

- Deployable every-five-frame learned translation inference: standalone K5 accuracy is better, but filter results regress two of three scenes.
- Learned short-pair rotation: gyro already achieves approximately 0.46° over 0.5 s.
- Broad depth-mask removal: most rejected neighborhoods are genuinely complex, not merely conservative mask artifacts.
- Production covariance reset: defect is real but did not improve accurate-oracle ATE and has not passed broader regression testing.

### Deprioritize or abandon in current form

- Goats filter: 3.34–3.56 m local ATE with extensions, versus 0.665 m for the then-current MSCKF. Even true velocity every six frames did not rescue hard warehouse/forest flights. Its cheapness comes from insufficient visual tracking.
- Simple top-two displacement-ranked MSCKF tracks: peak fuel changed only 3.852M→3.837M while ATE worsened 0.450→0.471 m.
- Scalar AR(1) whitening of translation factors: 0.624 m versus 0.450 m control.
- More rounds of the original velocity CNN recipe: standalone gains are below 1% and have not improved filter ATE.
- U16 exact accumulation kernel: bit-exact but fuel worsened 2.802M→2.842M.
- Simply increasing learned anchor frequency without modeling latency/correlation: previous sweeps and K5 tests do not support it.

## 13. Four Pareto-front research directions

### Direction A — Improve the current MSCKF

Immediate candidates:

1. Finish full translation/depth training and evaluate measurements standalone before fusion.
2. Test longer-horizon visual rotation and causal gyro-bias correction.
3. Introduce a bounded persistent learned-measurement bias state or fixed-lag factor treatment only after synthetic consistency and oracle-noise gates.
4. Re-test SO(3) covariance reset as part of a coherent backend branch, not as an isolated production patch.
5. Preserve origin-related information if late improvements to velocity/gravity cannot correct accumulated position.

Promotion gate: improvement on frozen screen and confirmation cohorts, no scene-specific regression tail, correct pair/latency accounting, and actual WASM fuel.

### Direction B — Reduce fuel on the current solution

The dominant peak coincidence is network + detector + MSCKF update. Next work should target scheduling or eliminating simultaneous peaks, incremental/bounded detection, structured covariance/update kernels, and actual neural quantization. Blindly reducing feature count has poor leverage because update construction is only one component and lost information raises ATE.

Reference to beat: r2 at 2,801,954 local peak with bit-exact trajectories.

### Direction C — Extreme cheap frontier

The approximately 1 M target requires a separate design, not a weakened version of the current MSCKF. Plausible ingredients are gyro-guided sparse tracking, known-rotation translation constraints, very small fixed state/window, information-ranked features with a rigorous rotation-compensated metric, and a truly tiny learned speed/scale prior. The Goats and raw-displacement top-two experiments are negative controls.

Gate: approximately ≤1.1 m local ATE near 1 M fuel is required to be competitive under the score; a low-fuel build at 3+ m is not useful.

### Direction D — Maximum accuracy/high compute

The demonstrated target is accurate relative translation, gravity direction, and long-horizon orientation. Promising high-compute families are:

- Learned metric depth + exact gyro-guided correspondences + robust multi-view translation.
- Large causal visual-inertial bundle adjustment with persistent landmarks and relinearization.
- Learned patch tracker trained from exact simulator visibility/correspondences.
- Sparse geometric transformer over feature tracks, intrinsics, IMU/preintegration, depth, and uncertainty.
- Expensive teacher VIO with depth/correspondence/optimization, followed by a causal student.

Do not claim an expected ATE for these architectures. First require standalone measurements to approach the noise thresholds in §11.

## 14. Current running work

### 14.1 Full translation pipeline

Directory: `research/stage2_translation_full/`

- Supervisor PID at snapshot: 2734491.
- Data child PID: 2734746.
- State: building data, **3,891/9,682 train**, 0/749 validation, no retryable failures.
- Next automatic phase: full 200-epoch training on GPU 7.
- Reservation: 80 GB.
- Status command: `python research/pipeline_status.py`.

The serial source path is network/range-I/O bound. A corrected 20-flight replay measured:

| Workers | Time | Speedup | Byte identity |
|---|---:|---:|---:|
| 1 | 106.565 s | 1.00× | 20/20 |
| 2 | 57.150 s | 1.865× | 20/20 |
| 4 | 35.706 s | 2.984× | 20/20 |

GPU acceleration is not useful for this stage. Production has **not** been migrated because shared receipt/status/range-budget writes, unique ID ownership, crash recovery, and graceful STOP semantics still need a production coordinator. The current STOP path sends SIGTERM rather than performing a cooperative per-flight shutdown.

### 14.2 Full depth pipeline

Directory: `research/stage2_depth_full/`

- Supervisor PID: 2849632.
- State: waiting for translation metadata/data-ready.
- Bootstrap and expanded training are complete.
- Next phases: render full labels, then 200-epoch full training on GPU 5.
- Reservation: 40 GB.
- Dense evaluator watcher PID: 2859273.
- Feature evaluator watcher PID: 2883828.

A two-flight render benchmark measured GPU 5 sequential at 10.19 s versus GPUs 5+7 parallel at 5.21 s, a 1.96× speedup with exact array parity. GPU 7 is not safe to plan for the full render because translation training becomes eligible at the same gate and has priority. A second renderer requires a cooperative lock and current-utilization check. Persistent scene batching is not implemented; the current worker reloads a scene per flight.

### 14.3 Full-depth geometry waiter

Directory: `research/stage3_depth_geometry_eval/`

- PID: 3337055.
- State: waiting for the completed full-depth checkpoint.
- It will verify manifest/provenance and automatically repeat the frozen eight-flight expanded evaluation.
- It does not train or render data.

### 14.4 Oracle quality sweep

Directory: `research/oracle_quality_thresholds/`

- Active screen process PID at snapshot: 3369656.
- Four evaluator workers maximum.
- Completed white-noise and persistent-scale results are in §11.
- At least nine screen arms were complete at the final report check; the angular sweep and follow-up brackets remained queued/running.
- A queued process waits for the run lock, then confirms 0.2%/0.5% white error and screens noisy translation with exact relative rotation.
- Lower persistent-scale and direction-bias brackets are queued behind those runs.
- Live command: `python research/oracle_quality_thresholds/summarize.py`.

### 14.5 Agent state

At this snapshot, the `oracle_quality_thresholds` Terra agent remains logically active because its detached sweep is ongoing. All other recent Terra agents have completed their assigned reports. Future delegated work should use Terra unless a different model is explicitly requested.

## 15. Staged next steps and decision gates

### Stage 2 completion — Finish scalable training

1. Let serial full translation preparation continue unless a crash-tested parallel production coordinator is implemented.
2. Train the full relative-translation model automatically on GPU 7.
3. Export fixed VAL24/CAL24 measurements using the existing hash-parity evaluator.
4. Compare 96, 512, and full models on K5/K10 standalone errors, bias, scene distribution, and temporal correlation.
5. Trigger full depth rendering/training on GPU 5.
6. Run dense, tracked-feature, and geometry evaluations through existing watchers.

Gate: full models must improve standalone held-out measurements materially and not merely training loss. No MSCKF integration should be promoted on standalone metrics alone.

### Stage 3A — Finish attainable-quality curves

1. Complete the current translation-noise, scale-bias, direction, tilt, and rotation sweeps.
2. Review the completed 0.2%/0.5% translation confirmation and the queued orientation and exact-rotation follow-ups on the second 24-flight cohort.
3. Evaluate translation noise with exact relative rotation to locate the Target-D floor.
4. Retune measurement covariance separately from injected noise; the current fixed 2 mm covariance is intentionally overconfident for noisy arms.
5. Add correlated and outlier structures only after independent noise curves are stable.

Gate: define quantitative measurement requirements for 0.15, 0.10, and approximately 0.05 m ATE.

### Stage 3B — Build measurements that can meet the gates

1. Improve depth coverage and metric scale, especially forests.
2. Train/use exact simulator correspondences for gyro-guided patch matching, visibility, and uncertainty.
3. Combine depth and correspondences in the corrected multi-view geometry solver.
4. Test longer-baseline visual rotation and causal gyro-bias estimation against the 0.46° gyro baseline.
5. Consider a sparse geometric transformer only after the reusable track/depth dataset is frozen and leakage audited.

Gate: standalone errors must be measured on asset-disjoint environments and approach oracle-derived thresholds.

### Stage 3C — Repair the backend/measurement model

1. Implement a small persistent translation-scale/bias nuisance state or bounded fixed-lag factor treatment.
2. Model common depth-scale uncertainty rather than treating all feature depths as independent.
3. Use delayed clone association explicitly; prior 0.2 s delayed oracle translation remained useful.
4. Carry SO(3) covariance reset consistently in the research branch.
5. Measure NIS/NEES per scene and over time; aggregate NIS can hide severe heterogeneity.
6. Preserve origin-related information if late state correction cannot repair accumulated position.

Gate: perfect and controlled-noise measurements must never be systematically harmful under matched covariance; learned measurements must beat same-policy controls on both screen and confirm sets.

### Stage 4 — High-compute teacher and Target D

1. Build the strongest causal geometry teacher using exact-trained correspondence, metric depth, long windows, persistent landmarks, and nonlinear optimization.
2. Separate strictly causal online results from noncausal smoothing.
3. Use teacher outputs for feature reliability, depth scale, observability, and covariance supervision—not only poses.
4. Explore inference up to the allowed billion-fuel range if accuracy warrants it.
5. Distill only after identifying which teacher measurements actually drive ATE.

Gate: demonstrate a causal accuracy improvement on frozen public confirmation data before investing in large-scale distillation.

### Stage 5 — Deployment and Pareto submissions

1. Port successful components to WASM and measure actual peak fuel, not FLOPs/native time.
2. Spread large neural inference across frames only if clone association and latency remain correct.
3. Combine one successful change at a time with r2 or the teammate's `snace_vsc` once its source arrives.
4. Evaluate local large validation and server-twin cohorts before spending one of three daily submissions.
5. Maintain separate Target A, current-MSCKF, and high-accuracy artifacts; the competition score still uses only the best single claimed area.

## 16. Artifact index

### Baseline and shared context

- `research/four_direction_loop/imported_r2_check/status.json` — r2 bit-exact fuel receipt.
- `research/pipeline_status.py` — compact read-only pipeline status.
- `research/high_accuracy_oracle_bundle/README.md` and `status.json` — 48-flight exact bundle.

### Translation learning and fusion

- `research/stage2_translation_intermediate/` — 96-flight model and training record.
- `research/stage2_translation_512/` — 512-flight model/checkpoints.
- `research/stage2_translation_512_evaluation/README.md` — 512 export and K10 fusion comparison.
- `research/stage2_translation_512_evaluation/artifacts/cross_model_comparison.json` — 96 vs 512 measurements/fusion.
- `research/stage2_translation_512_evaluation/k5_fusion/README.md` — K5 natural-horizon diagnostic.
- `research/measurement_calibration_round2/` — CAL24 residual statistics.
- `research/translation_frequency_round3/` — 0.5/1/2 s cadence experiment.
- `research/correlation_aware_fusion/README.md` — AR(1) whitening result.
- `research/fusion_consistency_round2/README.md` — Jacobian/covariance-reset audit.
- `research/stage2_translation_full/` — active full-data/full-training pipeline.

### Depth and geometry

- `research/stage2_depth_data/` — depth labels and corrected asset-disjoint manifest.
- `research/stage2_depth_full/` — active bootstrap/expanded/full pipeline.
- `research/stage2_depth_feature_eval/` — dense/proxy/actual-track evaluations.
- `research/depth_boundary_round2/` — mask and geometric-boundary audit.
- `research/stage3_track_depth_oracle/README.md` — exact track-centered depth oracle.
- `research/stage3_depth_geometry_eval/README.md` — eight-flight expanded/full evaluator.
- `research/stage3_depth_translation_geometry/` — earlier prototype; contains a lever-arm reference error and must not be used for final numbers.

### Orientation and oracle requirements

- `research/orientation_measurement_audit/RESULTS.md` — clone/gyro/tilt/yaw diagnostics.
- `research/oracle_quality_thresholds/README.md` — active measurement-noise sweep.
- `research/high_accuracy_oracle_bundle/status.json` — complete exact measurements.

### Fuel and cheap frontier

- `research/fuel_frontier_round3/REPORT.md` and `summary.json` — r2 component profile and rejected U16 kernel.
- `research/cheap_frontier_round3/README.md` — rejected top-two-track experiment.
- Earlier low-fuel/Goats history is summarized in the research brief and chat-derived notes; do not rerun it without a new visual frontend hypothesis.

### Operations

- `research/parallel_data_prep/README.md` and `benchmark_v2.log` — exact-parity concurrency benchmark.
- `research/stage1_20261128/storage/capacity_gate.py` — 600 GB policy/accounting.
- `research/pipeline_health_round2/health.json` — prior capacity/process health audit.

## 17. Reproduction and monitoring commands

Use the teacher environment for NumPy/PyTorch research scripts:

```bash
source /data/backups/rganapa/Sebastian/venv-teacher/bin/activate
cd /data/backups/rganapa/Sebastian/eecs116_projects
python research/pipeline_status.py
```

Live oracle-quality summary:

```bash
/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python \
  research/oracle_quality_thresholds/summarize.py
```

High-accuracy exact bundle summary:

```bash
python research/high_accuracy_oracle_bundle/summarize.py
```

Orientation audit:

```bash
/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python \
  research/orientation_measurement_audit/run.py
/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python \
  research/orientation_measurement_audit/analyze.py
```

GPU/process/storage snapshot:

```bash
nvidia-smi
ps -eo pid,stat,etime,pcpu,cmd | rg 'stage2_|oracle_quality|depth_geometry'
df -h /data
```

Do not use default system Python for scientific scripts; it lacks required packages. The simulator renderer uses `/data/backups/rganapa/Sebastian/venv-sim11/bin/python` and the viobench source at `/dev/shm/sebastian-vio/viobench`.

## 18. Repository and operational caveats

- Current Git HEAD: `26e46304c912bee836be51d3cc5f499a7fd7a8f4`.
- Most `research/` directories in this report are currently untracked, and `.gitignore` plus `tools/snapshot_vio_research.py` are modified.
- Before committing, include methods, scripts, reports, small manifests, and compact result JSONs only. Do **not** commit raw episodes, rendered datasets, large checkpoints, WASM build trees, caches, or credentials.
- A prior temporary GitHub token appeared in chat. It must never be copied into files, logs, commands, or this report; rotate/revoke it if it has not already been revoked.
- `stage2_translation_512_evaluation/artifacts/watcher_status.json` still records the original schema-mismatch failure. The repaired evaluation is complete and authoritative via `artifacts/512/evaluation_receipt.json` and `artifacts/cross_model_comparison.json`.
- The teammate's `snace_vsc` artifact/source is intentionally absent and should not be reconstructed from the server snapshot.
- Current GPU snapshot: eight H100 80 GB GPUs; GPUs 5 and 7 were idle at the report snapshot. Other GPUs had allocations and require cooperative ownership checks even if instantaneous utilization is low.

## 19. Most important conclusions for the next researcher

1. The dominant demonstrated opportunity is **accurate ongoing metric translation**, followed by **global tilt/gravity** and **coherent relative orientation**.
2. The current relative-translation model is learning real information, but its 0.09–0.19 m endpoint errors are far above the sub-percent oracle requirements produced by the current overconfident repeated-factor protocol.
3. The estimator/fusion problem is not solved. Simple white-noise, cadence thinning, scalar AR(1), and covariance reset experiments have not made learned translation beneficial across scenes.
4. Exact depth gives substantially better geometric translation than current learned depth. Improving depth metric scale and coverage, together with learned correspondences, remains a strong high-compute direction.
5. Short-horizon gyro rotation is already strong at about 0.46° RMS. The larger opportunity is likely accumulated gravity/yaw/bias control or longer-baseline visual rotation, not a generic short-pair rotation regressor.
6. A causal approximately 0.05–0.06 m ceiling is demonstrated with privileged measurements, but 0.05 m is at or below the current exact-bundle means. A stronger backend may be required for a robust 0.05 m deployment.
7. The best verified cheap improvement is r2's bit-exact fuel reduction. Weakening the visual frontend has consistently lost too much accuracy.
8. Complete the active full-data pipelines and noise sweeps before selecting a final architecture. The evidence supports modular measurement development plus a better backend; it does not yet support choosing a single final learned architecture.

