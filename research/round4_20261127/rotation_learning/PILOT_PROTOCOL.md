# Standalone rotation residual pilot

This is one bounded measurement-quality experiment, not a selected final model.
It trains a small native CNN/MLP with a fixed seed and compares IMU-only against
raw-image-pair plus IMU. The same held-out episode panel, labels, batch order,
optimizer, step budget, and initialization seed are used. Zero correction to
the raw-gyro relative rotation is the control.

Each label is the official-camera relative orientation over raw anchor frames
`a` to `a+5` (0.25 s). Inputs are causal at endpoint `b`: compact `frames0`,
raw-gyro `Rcum0`, `Vint0`, `K`, `Tbc`, and endpoint `fmean0/gmean0`. The model
target is only `Log(Rgyro_camera.T @ R_gt)`. Ground truth is not read in the
inference feature builder. Labels, frames, and checkpoints stay under `/tmp`.
The synthetic nonidentity-extrinsic check and raw-index/0.25 s checks pass.

Recipe: seed 116042; 25 epochs maximum; 1,250 optimizer steps per learned arm
and 2,500 combined maximum; batch size 512; AdamW 3e-4 with 1e-4 weight decay;
SmoothL1 on centiradian-scaled residuals; output correction norm capped at 5°;
two CPU threads. Atomic checkpoints every 50 steps and at epoch boundaries
support resume. The first attempt consumed 50 IMU-only optimizer steps but
failed before saving a checkpoint because `checkpoints/` did not exist. The
50-step budget reservation is preserved in `global_steps.json`; the restart
begins from the declared seed and retries once, keeping the run capped at 2,500
optimizer attempts. The preflight now creates the directory and verifies an
atomic small-state write/reload before training. No sweep is queued.

The local validation panel has 24 flights (8 per class) from local VAL ZIPs.
It has zero episode overlap and zero overlap under a proxy key (GLB basename,
otherwise catalog+scene). It covers 8 room proxy scenes and 2 each in forest
and warehouse. Geometric asset identity is unverified; describe the panel as
proxy-disjoint, not geometrically proven unseen. Report angular median/p90,
per-axis RMS and bias, per-flight mean bias, lag-1 error correlation, per-scene
metrics, and composed full-flight rotation drift. The task's fixed 0.25 s labels
do not yet match adaptive deployed clone intervals (about 0.15–0.4 s); this is
deployment parity pending.

The local oracle field is IMU/body relative attitude, whereas this pilot's
measurement and labels are camera-frame relative rotations. An EKF adapter must
convert with `D_body = R_body_camera @ D_camera @ R_body_camera.T` and fuse at
the matching clone timestamp (or account for inference delay). That adapter is
outside this standalone quality run.

Detached supervisor PID, worker PID, GPU lease, progress, and log are recorded
in `gen3/research/round4_20261127/rotation_learning/pilot_status.json`,
`pilot.log`, and `gpu3_rotation_learning.lease/lease.json`. This run does not
evaluate VIO ATE, WASM fuel, or deployment performance.
