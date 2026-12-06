# Stage1 frequent smallA2 inference pilot

Status: actual synchronous sliding K=5 inference implemented and exercised on one screen flight per class for periods 1, 5 and 10. The pinned baseline WASM was rebuilt in `builds/s1freq_base/` and its SHA-256 matches the manifest exactly: `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`.

## Implementation

`make_sliding.py` derives each arm from the pinned `base_sn.c`; no baseline file is modified. The candidate keeps six 64x48 grayscale images in a ring and stores cumulative raw-gyro orientation, integrated acceleration, per-step IMU means, and input timestamps for each ring entry. For endpoint `f`, it reconstructs the exact model pair `[f-5,f]`, computes the relative rotation and delta velocity features from the saved cumulative states, and uses the current endpoint state as the measurement reference.

Each due prediction resets the SN scratch arrays and invokes all 9 smallA2 microsteps synchronously in the current `step()` call. It reuses one serialized inference runtime; it does not overwrite an in-flight prediction. The velocity update uses the existing VK clone/covariance path. The first prediction retains the exact startup scale; subsequent scheduled updates use the existing periodic re-anchor scale. The existing TC monitor events (fire types 1–5) are preserved: triggered windows use `TC_RE_SCALE` and configured map flush; scheduled windows use `LV_PSCALE`. No gyro clamp, startup prior, or model weight changed.

## Acceptance checks

- Rebuilt baseline hash equals the pinned Stage1 baseline hash.
- All candidate screen smoke flights completed, and every requested window completed with exactly one velocity update.
- All three class flights completed for each arm after the TC-trigger correction; all requested inference windows completed. The earlier first-window prefix parity check preceded this correction and is not claimed for the final builds.
- A clean, trace-free p1 build produced an estimate file bit-identical to its telemetry build on the forest smoke flight.
- Logs record pair start time, endpoint arrival time, measurement-target time, completion input time, endpoint frame, output velocity, and update count. Since inference and update run synchronously in the endpoint step, completion has the same stream timestamp as its target; this is not a CPU wall-clock latency measurement.

## Screen smoke results

Data: the first flight from each Stage1 screen class only. The ATE values are diagnostics from 3 flights, not a performance estimate.

| Arm | Forest ATE | Room ATE | Warehouse ATE | Predictions completed per 60 s flight | Peak fuel across these flights |
|---|---:|---:|---:|---:|---:|
| Pinned baseline (period 10 scheduler) | 0.318 | 0.251 | 0.386 | 113 / 111 / 23 | 3.71 M |
| Sliding period 10 | see `sliding_results.json` (post-trigger rebuild) |
| Sliding period 5 | see `sliding_results.json` (post-trigger rebuild) |
| Sliding period 1, same covariance | see `sliding_results.json` (post-trigger rebuild) |
| Sliding period 1, separate covariance arm (`tc_lcscale` x sqrt(5) after first prediction) | see `sliding_results.json` (post-trigger rebuild) |

Period 1 issues 1,195 distinct K=5 pair predictions and applies one velocity update for each; these overlapping predictions are correlated. The covariance arm multiplies the later updates' standard deviation by `sqrt(5)` as a rough overlap correction. It is a separate one-factor diagnostic and has not been calibrated. After preserving TC monitor fire events, the corrected three-flight means are p10 0.373 m, p5 0.396 m, p1 0.491 m, p1+sqrt(5) 0.322 m; pinned baseline 0.318 m. These small diagnostics do not establish an overall gain, and warehouse remains worse. The covariance arm is uncalibrated. First-window parity was not rechecked on the final trigger-preserving builds. Periods 5 and 10 also did not pass a broader screen gate. The 24-flight screen was not launched.

The earlier serialized scheduler-only period diagnostic remains in its old `evals/p5`, `evals/p1`, and `diagnostic/` outputs. It did not test overlapping windows; the results above do.

## Reproduction and artifacts

- `build_sliding.py PERIOD COVARIANCE_SCALE`: builds isolated p1/p5/p10 arms. The clean source has `SLIDE_TRACE` and `SN_DEBUG` disabled for non-instrumented use; the saved evaluation WASMs include trace logs for target timing.
- `run_sliding_smoke.py ARM`: evaluates the first Stage1 screen flight in each class, with two workers maximum and resumable evaluator output.
- `build_sliding_clean.py`, `run_sliding_clean.py`: clean-vs-trace trajectory parity check.
- `sliding_results.json`, `status.json`: per-flight scores, per-window counts, first-target timing and parity gates.
- All builds, logs, and eval outputs are isolated under this frequency directory. No holdout, hidden evaluation, upload, or training was used.
