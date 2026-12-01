# Bounded rotation residual pilot result

**Gate failed.** The image+IMU residual model did not beat raw gyro or IMU-only
on the local validation panel. Do not integrate this model into the filter.

## Run and data

The fixed recipe used seed 116042, 25 epochs maximum, 1,250 steps per learned
arm, 2,500 global optimizer attempts, batch 512, AdamW (3e-4, 1e-4), and two
CPU threads. The first process consumed 50 IMU-only steps, then failed before
its first save because the checkpoint directory was missing. Those 50 attempts
remain charged. The one bounded restart passed checkpoint write/reload
preflight, saved both arm checkpoints, completed at exactly 2,500 global
attempts, and released the GPU5 lease. Checkpoints and per-pair arrays remain
under `/data/backups/rganapa/Sebastian/tmp/r4_rotation_pilot`.

Training used 128 episodes / 30,592 pairs (42 forest, 44 room, 42 warehouse).
Validation used 24 local VAL episodes / 5,736 pairs (8/class). It has zero
episode overlap and zero overlap under proxy scene keys (GLB basename, otherwise
catalog+scene): 8 room keys and 2 each for forest and warehouse. Geometric asset
identity is unverified, so this is proxy-disjoint only.

## Angular error

All errors are degrees at a fixed 0.25 s interval. Corrections are norm-clipped
to 5 degrees. IMU-only and image+IMU use the same train/validation pairs.

| Arm | Mean | Median | P90 | 60 s composed drift, mean / P90 |
|---|---:|---:|---:|---:|
| Zero correction, raw gyro | 0.371 | 0.359 | 0.568 | 56.31 / 88.79 |
| IMU-only residual | 0.374 | 0.365 | 0.571 | 57.73 / 92.34 |
| Image + IMU residual | 0.434 | 0.423 | 0.673 | 59.41 / 90.08 |

IMU-only reduced median error on 10/24 flights; image+IMU did so on 4/24. Median
per-flight median-error deltas versus raw gyro were +0.0035 degrees (P90 of
deltas +0.0345) and +0.0622 degrees (P90 +0.1139), respectively. All three
classes regressed for image+IMU: median/P90 were 0.400/0.628 forest, 0.465/0.731
rooms, and 0.405/0.647 warehouse. Per-scene metrics are in
`/data/backups/rganapa/Sebastian/tmp/r4_rotation_pilot/pilot_results.json`.

The mean per-flight residual-error bias (xyz degrees) was `[0.0236, 0.0462,
0.0539]` for raw gyro, `[0.0115, 0.0510, 0.0632]` for IMU-only, and `[-0.0026,
0.0274, 0.0692]` for image+IMU. Lag-1 error correlation by axis was `[0.035,
0.014, 0.017]`, `[0.064, 0.020, 0.038]`, and `[0.187, 0.137, 0.158]` respectively.

## Shared error and decision

The Pearson correlation between raw-gyro rotation error and model residual
error was very high for IMU-only: xyz `[0.958, 0.997, 0.961]`, error-magnitude
correlation `0.924`, mean vector cosine `0.963`. Image+IMU reduced this shared
error but still had xyz correlations `[0.802, 0.872, 0.806]`, magnitude
correlation `0.617`, and vector cosine `0.785`. This is not an independent
measurement; a naive filter fusion risks overconfidence.

Stop this learned rotation lane at the standalone gate. The pilot does not
support image-derived rotation improvement, filter integration, VIO ATE, or WASM
fuel claims. Its fixed 0.25 s cadence also does not match adaptive deployed
clone intervals (about 0.15–0.4 s). The local oracle's positive fixed-five
fusion result establishes local measurement headroom, not a learned model win.

The required body/camera state adapter remains unimplemented. The learned label
is a camera-frame delta; conversion to the EKF body-frame convention requires
`D_body = R_body_camera @ D_camera @ R_body_camera.T` and fusion at the matching
clone timestamp, including inference delay if present.
