# Shared controls for all four research directions

These tests separate measurement limitations from estimator limitations. They do
not define deployable systems. Ground truth is permitted only in local diagnostic
experiments, never in inference candidates or competition submissions.

## Verified metric control

`../venv-teacher/bin/python -B research/four_direction_loop/zero_control.py --out ../gen3/research/round4_20261127/zero_control.json`

Using the pinned local competition evaluator, 12 flights (4 rooms, 4 warehouses,
4 forests) passed. Exact ground-truth states yield at most
1.2533813263245282e-15 m unaligned ATE; normal 9-significant-digit text serialization
yields at most 3.317403426908454e-8 m. No frames are filled. This is floating-point
zero, not an accuracy claim for a causal model. No rendering or neural inference
is involved, so its runtime says nothing about estimator compute requirements.

Replacing the reported quaternion with the true quaternion, while preserving
estimated positions, left all 12 baseline ATEs unchanged. Conversely, true
positions with identity orientation yield numerical-zero position ATE despite
incorrect orientation. Orientation interventions must therefore enter the
estimator, not just its output quaternion, to test orientation-induced drift.

The state convention is T_c0_ck: camera k relative to the first camera frame;
twist is expressed in camera k axes. Episode.ground_truth_state() in the pinned
evaluator is the authoritative conversion, including extrinsics. Camera-zero z
is not generally gravity vertical. The installed teacher-venv package can differ
from the pinned evaluator's invalid-frame policy; use research.wasm_eval.SRC.

## Shared matched ablations

For each lane, reuse the same frozen episode/scene manifests and measurement
schedules wherever practical. Required labels:

1. Current matched baseline, intervention harness disabled.
2. Intervention harness enabled, measurements disabled: output identity gate.
3. True tilt/gravity direction, estimated yaw preserved.
4. True full relative orientation, including heading.
5. Perfect camera/IMU velocity, with the exact frame convention documented.
6. Perfect velocity plus true tilt.
7. Perfect velocity plus full orientation.
8. True output states as a scorer sanity control, separate from VIO experiments.

For 3/4, distinguish initialization-only from ongoing corrections. Record frame
frequency, assumed covariance, gating, delay, state/cross-covariance effects,
clone treatment and whether existing visual/learned measurements remain active.
A gravity-vector EKF update is a measurement, not an exact state replacement;
residual orientation errors must be reported before calling the result perfect.
Naive state replacement can invalidate covariance and clone correlations. It may
still be a diagnostic but must be labeled and compared separately.

## Reading the 0.185 m oracle result

The earlier result is perfect *body-frame velocity measurements* every 0.5 s,
with assumed 0.02 m/s sigma, not continuous exact world velocity or exact position.
The pool contains no warehouses and overlaps the pilot. Residual ATE can include
orientation/heading, inter-update inertial propagation, finite measurement weight,
position error accumulated before corrections, and fusion inconsistency. It does
not isolate tilt. The new balanced screen and disjoint confirmation must measure
these effects rather than assume their cause.

## Gates

A passed oracle establishes headroom for that observation and fusion protocol.
A standalone learned measurement must additionally pass causal input/label
separation, frame/timestamp parity, noise/correlation/uncertainty checks, integrated
paired ATE, scene-tail checks, disjoint confirmation and actual WASM fuel before
promotion. Maximum-accuracy candidates may use billions of fuel, but remain
strictly causal with bounded memory/iterations. The 745-flight test holdout and
hidden evaluator remain untouched. Stagnation should stop repeated failed sweeps;
combine only demonstrated complementary changes into a separate candidate.

## Repository/data boundary

Commit methods, scripts, manifests, aggregate research evidence and Markdown.
Keep raw flights, frames, dense labels, per-frame trajectory dumps, checkpoints
and compiled artifacts local or on Hugging Face. Do not upload more model/data
binaries in future research commits. Do not rewrite already published history
without an explicit request. Local dataset working-set cap is 600 GB.

## Additional orientation reintegration sensitivity (12 balanced flights)

The separate `reintegration_controls.py` integrates ground-truth camera velocity
using saved baseline rotations, rotations with only gravity tilt corrected,
rotations with only heading corrected, or full true rotations. These are offline
sensitivities with no filter feedback, not downstream MSCKF improvements.

At 20 Hz, mean per-episode ATE (room / warehouse / forest) is:

- Estimated rotation: 0.14455 / 0.52031 / 0.24001 m.
- True gravity tilt, minimal correction: 0.11978 / 0.46264 / 0.23934 m.
- True heading, estimated tilt preserved: 0.06958 / 0.12131 / 0.10359 m.
- Full true rotation: 0.000791 / 0.000400 / 0.000397 m.

Heading correction is the closest-to-GT rotation obtainable by left-multiplying
estimated attitude by a rotation about the true gravity vector in camera-zero
coordinates. It leaves estimated body-frame gravity unchanged. This avoids using
camera-zero z as vertical or an Euler-yaw approximation. The true-tilt correction
similarly uses minimal gravity alignment and does not add a gravity-axis twist.
Neither is a diagnosis of the filter's initial absolute gravity state, which is
not recoverable from the reported relative quaternion alone.

At 2 Hz, even full true orientation with constant-velocity propagation between
updates gives 0.30234 / 0.08132 / 0.08816 m. Those numbers omit inertial propagation
and therefore must not be compared as equivalent to the 0.185 m MSCKF velocity
oracle. They demonstrate that update schedule and propagation method also matter.
