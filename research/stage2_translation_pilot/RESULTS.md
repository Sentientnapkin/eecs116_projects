# Stage 2 bounded finite translation pilot

## Scope

This is a fixed 96-flight TRAIN / 24-flight VAL pilot, balanced at 32/8 flights per class. The flight manifest was frozen before labels or training. The full cache memberships are 9,682 TRAIN and 749 VAL flights; the pilot does not claim that the available training set is saturated or that 96 flights are sufficient. Validation flight IDs were drawn from the 275 locally available metadata ZIPs that are also in the exact VAL cache. All windows from a flight stay in one split. The frozen Stage 1 screen and confirmation cohorts were excluded; TEST745 was not opened.

The six-shard Stage 1 set is used only for an 8-update CPU loader/model wiring diagnostic on its three TRAIN flights, with forward-only checks on its three VAL flights. It has no checkpoint and is not the training corpus, model-selection input, or generalization evidence for this pilot. The separate diagnostic receipt is `stage1_loader_diagnostic.json`. This pilot creates exact finite body-displacement labels at K5 (0.25 s) and K10 (0.5 s) from pose GT interpolated at exposure-midpoint camera times. The source image mapping is phase0 cache index `j` to raw source camera frame `5*j`; endpoints are `j+1` and `j+2`. Inputs are cached 128x96 image pairs, causal physical IMU summaries, duration/horizon, and calibrated intrinsics. GT remains target-only. No velocity-times-dt labels, full video downloads, WASM, or ATE evaluation are used.

The separate Stage 1 oracle result (24-flight confirmation: 0.63643 m baseline to 0.16984 m perfect; 0.31733 m at 5% and 0.36641 m at 10% white noise) motivates testing finite translation. It is an oracle result and does not imply that this learned pilot generalizes.

## Bounded data construction

The capacity reservation is 2,000,000,000 bytes through the Stage 1 shared gate, with a 1,000,000,000-byte materialization cap. Remote TRAIN metadata is read through byte ranges only, capped at 384,000,000 aggregate bytes and 8,000,000 bytes per archive. Validation metadata comes from already local ZIPs. Image NPZs are read only from exact split cache membership. Fixed manifests, source/cache hashes, range receipts, per-flight shards and output hashes are recorded alongside this report. No fallback to whole remote archives is permitted.

## Models and fixed training policy

The learned arms are a train-only ridge baseline on physical IMU summary, duration, K5/K10 indicator and intrinsics, and one small two-image-channel CNN with those same auxiliary inputs. A zero-displacement baseline is also reported. The CNN has a fixed seed, fixed optimizer and batch size, a 20-epoch cap, a declared four-epoch patience rule on the equal-flight-weighted validation displacement norm, atomic best-checkpoint writes, and a two-hour GPU budget. GPU 7 requires a nonblocking task flock and a utilization/memory recheck; other GPUs are not used. A real-data minibatch forward/backward smoke runs before training. If GPU 7 is occupied, only the CPU smoke runs and the GPU job is marked queued.

Metrics are computed per flight, separately for K5 and K10, with axis MAE, persistent body-frame bias, lag-one residual autocorrelation, pooled error percentiles, and speed-conditioned relative magnitude error with speed thresholds. The model has no uncertainty head. Gravity-vertical error is omitted because GT gravity is not supplied as a metric-only array. The 24-flight VAL is a development holdout used for declared early stopping, so these figures are pilot validation results, not a final untouched benchmark. Environment overlap is reported from available roster and episode metadata; no unseen-scene claim is made unless the metadata supports it.

## Data build result

**Status:** labels ready; flight manifest, per-flight NPZs, join receipts and hashes are frozen.

- 96 TRAIN flights / 24 VAL flights; 32/8 per forest, room and warehouse.
- 45,792 TRAIN rows / 11,448 VAL rows (477 per flight: 239 K5 and 238 K10).
- No flight overlap; all examples were generated from exact split cache members. Frozen screen/confirmation cohorts were excluded and TEST745 was not opened.
- TRAIN metadata range bytes: 241,306,862 of 384,000,000 allowed. Per-archive cap: 8,000,000 bytes. Materialized shards: 283,936,104 of 1,000,000,000 allowed. The 2 GB shared capacity reservation passed against 333,383,860,224 known occupied bytes, under the 600 GB cap.
- VAL ZIP metadata is local. The selection was constrained to 275 local validation ZIPs that also belong to the exact 749-flight VAL cache.
- Every cache frame used is 128x96; labels preserve the calibration stored for that pixel grid. No second resize or half-scale transform is applied.
- The available TRAIN roster contains scene and scene-variant metadata. VAL episode configs contain episode timing/name only; comparable scene/mesh keys are absent. Environment overlap is therefore **unknown**, and no unseen-scene claim is made.

`fixed_manifest.json`, `metadata_join_receipt.json`, `status.json`, and `data/*.npz` contain exact IDs, source/cache hashes, range receipts, label provenance, environment key availability, and artifact SHA256 values. `artifact_hashes.json` inventories source, manifest, shard, checkpoint, and run-status hashes. The four-example CPU real-data smoke passed for both K5 and K10 with finite gradients.

## Training result

**Status:** complete on GPU 7 under the nonblocking task lock. The CPU real-data minibatch passed for K5 and K10 before launch. One initial worker attempt failed before the CNN training loop because the ridge prediction helper expected a Torch `.eval()` method; this was fixed and the detached run was restarted cleanly. No CNN steps or evaluation runs occurred in the failed attempt.

The fixed CNN completed 16 epochs, 11,456 optimizer steps, and early-stopped after four non-improving epochs; the best validation epoch was 12. Seed 116, batch 64, AdamW `lr=0.001`, weight decay `0.0001`, SmoothL1, and the patience rule were fixed in advance. Runtime was 62.9 s. GPU 7 peak allocated memory reported by Torch was 51,509,760 bytes. The model has 8,579 parameters; ridge has 60 coefficients and zero-motion has none. The atomic best checkpoint is `best_small_pair_cnn.pt` (SHA256 `47485493b20c4884917c2ab892e5562eb9caca06c0cc7979c79f3fdb3f655e03`).

| Fixed arm | TRAIN mean | TRAIN K5 | TRAIN K10 | VAL mean | VAL K5 | VAL K10 | Train–VAL gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero displacement | 0.4897 m | 0.3282 m | 0.6518 m | 0.4706 m | 0.3153 m | 0.6265 m | — |
| IMU + dt + intrinsics ridge | 0.4632 m | 0.3154 m | 0.6116 m | 0.4654 m | 0.3193 m | 0.6121 m | 0.0022 m |
| Two-image CNN + IMU + dt + horizon + intrinsics | 0.4078 m | 0.2790 m | 0.5372 m | 0.4416 m | 0.2986 m | 0.5853 m | 0.0338 m |

The CNN lowers the pilot VAL mean error by 0.0238 m relative to the IMU ridge baseline and by 0.0290 m relative to zero displacement. The train–VAL gap and its selected validation checkpoint show that this small pilot still overfits; these values are not evidence of broad scene generalization. VAL CNN axis MAE is `[0.2765, 0.2076, 0.1643]` m, persistent body-frame bias is `[0.0493, 0.0233, -0.0311]` m, and K5/K10 lag-one residual-norm autocorrelation is `0.680 / 0.742`. Pooled VAL norm-error percentiles (50/90/95/99) are `0.377 / 0.841 / 0.996 / 1.338` m. Flight-weighted relative displacement-magnitude error among examples with GT speed at least 0.1 / 0.5 / 1.0 m/s is `0.658 / 0.556 / 0.576` for the CNN; zero-motion is 1.0 by construction. The full per-flight K5/K10 metrics, bias, axis errors, lag correlations, percentiles, speed-conditioned errors, and learning curves are in `training_status.json`.

This 24-flight VAL is used for early stopping and is therefore a development holdout, not a final untouched benchmark. Validation source metadata does not reveal comparable scene/mesh identifiers, so environment overlap remains unknown. No TEST745, Stage 1 screen/confirmation result, hidden evaluation, ATE, or architecture-selection loop was used. No expansion to 512, 2,048, or all 9,682 flights is triggered.
