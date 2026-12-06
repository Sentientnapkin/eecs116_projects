# Four-direction coverage and next efficiency gate (2026-11-28)

## Coverage audit

| Direction | Existing gate | Evidence | Decision |
|---|---|---|---|
| Current MSCKF accuracy | `MAX_DEPTH=20` matched 54-flight screen | Mean ATE delta +0.03530 m; room +0.10425, warehouse -0.04909, forest +0.05074. Round 5 review also documents larger-clone tests as failed/inconclusive. | Stagnant. Do not repeat depth, clone, observation, or governor sweeps. |
| Current solution fuel | Six flights x 1,200 frames, instrumented actual-WASM component profile; EDGE=0 screen | MSCKF build/update is 41.9% of traced mean. EDGE=0 reduced screen peak 3.852M to 3.560M, but regressed paired mean ATE +0.0632 m and warehouse +0.1654 m. Existing exact kernels are active; `F_REUSE` is ineffective with `ITER_UPD=1`. | No candidate promotion. Next low-cost useful gate is finer actual-WASM attribution inside `build_rows` versus EKF `update` on the same six-flight 1,200-frame profile workload. This identifies whether an unused exact kernel is worth a one-factor test. |
| Extreme cheap | `LC_ENABLE=0` matched 24-flight screen; prior goats/clone-cut evidence | Removing the learned path regressed mean ATE +1.5632 m and increased peak fuel 3.852M to 4.220M. Round 5 also cites `MAX_CLONES=6` as worse ATE for only small fuel savings. | Closed for current removal/starvation routes. No supported cheap estimator candidate. |
| Maximum accuracy | Matched velocity/tilt/full-orientation oracle controls; cached learned fusion; rotation residual pilot | Oracle ceiling is large but non-deployable. Cached fusion supplement regressed +0.04569 m on screen; replacement regressed +0.21049 m. Rotation image+IMU residual pilot was worse than raw gyro and IMU-only (0.434° vs 0.371° raw mean). | Strong oracle diagnostics are not a deployable lead. Stop current rotation/fusion variants pending a new causal rotation measurement. |

## Recommended single next gate

Run an instrumentation-only split of the existing MSCKF segment into `build_rows` and `update`, using the exact frozen `snace6e1` source/flags and the already frozen six-flight `fullprof_flights.txt` workload (two room, two warehouse, two forest; 1,200 frames each; two workers maximum). This is the least expensive evidence-producing step: no model or filter behavior changes, no new dataset, no screen/confirmation spend, and no hidden-test access. Preserve the current anchor and all existing output paths. Verify instrumented trajectory/twist identity against the baseline before reading fuel deltas. Continue to a one-factor exact-kernel experiment only if the split points to an existing unused optimization target; otherwise record fuel stagnation.

The isolated bounded runner is `profile_msckf_split.py`. Its default only validates and prints the proposed profile manifest. Run `python research/four_direction_loop/efficiency_review_20261128/profile_msckf_split.py --run` later when the shared worker limit permits. It writes only under its own `results/` directory and uses a unique build name; this turn did not execute that mode.

No candidate ablation or evaluation job was launched in this turn. This audit found no supported behavior-changing candidate. Existing source and result evidence is summarized from `research/round4_20261127/accuracy/NOTES.md`, `research/round5_20261128/efficient_accuracy/STATUS.md`, `research/round5_20261128/speed_direction/RESULTS.md`, `research/round4_20261127/rotation_learning/RESULTS.md`, `../gen3/research/round4_20261127/fuel/STATUS.md`, and `../gen3/research/round4_20261127/cheap/STATUS.md`.

## Live-work check

`research/four_direction_loop/status.py` reported all listed round 4 jobs complete; `ps` showed no matching active VIO/fuel/accuracy job. Root's current independent data/depth work remains outside this audit. No new CPU worker was started.
