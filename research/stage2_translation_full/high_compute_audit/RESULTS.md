# High compute direction audit: orientation versus finite relative translation

## Existing evidence reviewed

This audit reads saved research products only. It does not build/run a WASM estimator, train a model, or touch GPU 7/5, data, production sources, or the current best artifact. `audit_existing.py` reads the completed round-4 strong-oracle screen/confirmation score files, the saved exact-GT scorer control, and current local Stage 2 statuses. Its machine-readable output is `audit_results.json`.

### Exact ground-truth scoring check

The pinned local scorer passed on 12 episodes (4 per room, warehouse, forest). Exact GT positions produced maximum unaligned ATE **1.25e-15 m**; 9-significant-digit serialization gave maximum **3.32e-8 m**. Replacing only the output orientation left all baseline position ATEs unchanged. This confirms the score path and the key distinction: orientation helps ATE only through estimator tracking, propagation, and fusion, not by changing the reported quaternion.

### Matched current-estimator oracle panel

The saved round-4 panel has 24 screen episodes and 24 episode-disjoint confirmation episodes, balanced 8/class. The `OR=1` disabled intervention matched the anchor exactly on every episode. All reported arms completed all 24 episodes. Candidate-minus-control paired deltas below are descriptive episode bootstrap intervals (20,000 resamples); episode bootstrap is not scene-clustered, and the two panels share scene identities.

| Contrast | Screen delta ATE | Confirmation delta ATE |
|---|---:|---:|
| Perfect body-velocity measurement vs anchor | -0.280 m [-0.340, -0.224] | -0.442 m [-0.547, -0.339] |
| Live true tilt only vs anchor | -0.040 m [-0.095, +0.012] | -0.112 m [-0.231, +0.010] |
| Live true relative rotation only vs anchor | -0.086 m [-0.151, -0.020] | -0.136 m [-0.220, -0.054] |
| Perfect velocity + true tilt vs perfect velocity | -0.031 m [-0.062, -0.001] | -0.041 m [-0.069, -0.013] |
| Perfect velocity + full orientation vs perfect velocity + true tilt | -0.071 m [-0.139, -0.025] | -0.052 m [-0.086, -0.021] |

The velocity sensor in this experiment supplies true instantaneous body/camera velocity every 10 frames (0.5 s), assumes 0.02 m/s sigma, and has zero injected noise. This is not the finite relative-translation observation produced by Stage 2. Separate earlier 48-flight evidence measured anchor 0.56848 m versus perfect-velocity oracle 0.18505 m and IID 0.1 m/s velocity noise 0.39839 m. That pool overlaps the pilot and contains no warehouse episodes; it measures velocity-observation headroom, not predicted relative-translation quality.

Thus, measured downstream headroom is substantial for perfect velocity. True tilt alone is small and inconsistent on the baseline in the 24+24 strong panels. With perfect velocity present, true tilt adds a smaller, repeatable reduction; full relative orientation adds further improvement over tilt. This does not apportion the current learned finite-translation error, because the estimator oracle consumes velocity, not finite clone-to-clone displacement.

### Other reviewed signals

- Existing orientation reintegration controls are offline GT-velocity integrations with no filter feedback. In the 12-flight panel, 20 Hz true tilt reduced mean ATE from 0.1446/0.5203/0.2400 m to 0.1198/0.4626/0.2393 m (room/warehouse/forest); heading-only reduced it to 0.0696/0.1213/0.1036 m; full rotation to roughly 0.0004 m. These results reinforce that tilt does not explain all orientation headroom. They are not filter interventions.
- The `MAX_DEPTH=20` MSCKF change regressed on its 54-episode screen: paired mean delta **+0.0353 m** (room +0.1042, warehouse -0.0491, forest +0.0507); no confirmation was triggered. The new stage2 depth-image work is only at the one-render smoke/provenance stage, with model training false. It does not yet offer a depth estimator to compare.
- The rotation-residual learning pilot failed its standalone validation gate: image+IMU residual error regressed versus raw gyro and IMU-only; no integration is justified from that pilot.
- The full Stage 2 finite-displacement pipeline is currently in its `data` phase (per `pipeline_status.json`); no trained spatial model checkpoint or predicted displacement artifact is available yet. Config intends 9,682 train / 749 development flights, 200 epochs, and GPU 7. Its validation is development data, and its data recipe makes no test-set claim.

## Next causal high compute diagnostic

Run a fixed, paired 3-by-2 intervention matrix in the existing local current-estimator harness once the Stage 2 model checkpoint and causal inference adapter are available. Freeze one screen panel and a disjoint confirmation panel, matched to the oracle flight schedule, with room, warehouse, and forest coverage. Keep the same estimator source, clone cadence, update covariance, and all non-target measurements in each cell.

| Orientation input | Finite translation input: model prediction | Finite translation input: exact GT relative displacement |
|---|---|---|
| Current estimated orientation | A | B |
| Minimal true gravity-tilt correction, yaw gauge preserved | C | D |
| Exact GT relative orientation at matched endpoints | E | F |

Keep the current estimator without relative-translation updates as the common anchor. At each fixed endpoint pair, the exact-GT arm should be a body-frame relative displacement from the exact older clone to the current live state with the same timestamp, update cadence, and covariance as the predicted arm. Do not use GT orientation or position in the model input. Log attempted/accepted updates, frame and reference-clone IDs, endpoint times, prediction residuals by axis and horizon, innovation statistics, attitude/gravity residuals, ATE, filled frames, and per-flight deltas. First screen all six cells; only if a paired gate passes, use the already frozen disjoint confirmation panel.

The decisive paired quantities are:

- **Finite-translation measurement headroom:** B−A (current orientation) and F−E (full orientation). These replace the model displacement by exact GT at fixed orientation and protocol.
- **Tilt headroom:** D−B (exact relative translation fixed) and C−A (predicted translation fixed).
- **Remaining orientation/heading headroom:** F−D and E−C, separating full relative orientation beyond gravity tilt.
- **Interaction:** whether the translation-oracle gain changes across A/B, C/D, E/F. Report it instead of assuming the two errors add independently.

The GT relative displacement must use the same finite horizons and body/camera frame convention as the learned label. The current pilot explicitly labels body-frame displacement at K5/K10; its 0.25/0.5 s windows must not be compared to the older 0.5 s instantaneous-velocity oracle as if they were identical observations. If the full model predicts only K5, use K5 for the first gate; do not synthesize K10 outputs.

## Follow-up: exact finite relative-T smoke completed

A later code search found the established relative-body-translation EKF oracle in Stage 1. It was reused in an isolated exact-frame fork and checked on three existing pilot VAL flights; details, source, synthetic Jacobian check, status, and logs are in [relative translation oracle](relative_translation_oracle/RESULTS.md). The new smoke pins the frame pair to `(k-10,k)` and exposes an important clone-availability mismatch: with tilt enabled, warehouse accepted a different set of exact pairs from the perfect-relative-T arm. The isolated result is therefore a correctness/feasibility smoke, not a causal aggregate estimate. The next gate is to export a frozen exact-pair schedule and make clone availability matched, or stop the intervention if this cannot be done without changing all arms to a new matched backend.

The 3-flight smoke's trained-model input branch is still pending the Stage 2 full checkpoint. That branch must remain separate from the ground-truth-only relative-T oracle.
