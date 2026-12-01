# Relative-translation data and model setup

## Result

No finite-displacement training shard was created. The existing reusable cache is `/data/backups/rganapa/Sebastian/gen3/agents/net/cache/{train,val}`: 9,682 training archives and 749 validation archives. The train and validation filename sets have zero exact ID overlap. Three deterministic archive representatives from each split have the same observed schema: `frames0/2`, `Rcum0/2`, `Vint0/2`, `fmean0/2`, `gmean0/2`, `vb0/2`, camera intrinsics, and `Tbc`. They lack GT world position, GT pose trajectory, image/IMU timestamps, exposure timing, and raw interval IMU samples. Receipts and key inventory are in `status.json`.

The cache can support existing velocity targets, but cannot produce the requested relative-position labels. In particular, neither `vb * dt` nor integrated IMU velocity is substituted for displacement. `actual_examples_written` is zero and the output shard is `none`. No download or bulk decode was needed; no capacity reservation was requested. The whole numbered flight-ID split was compared, while cache key schema was sampled from three archives per split.

A small CNN prototype accepts a two-frame grayscale pair and a 12-value causal IMU-window summary and predicts a 3D displacement. Its synthetic forward/backward smoke passed. This confirms tensor plumbing only; it is not training or evidence of performance.

## Required builder schema and label

For each source flight provide aligned `timestamp_s`, `position_world_m`, and `rotation_world_body` arrays. Image timestamps must represent exposure midpoints. For camera-head labels, use calibrated `Tbc` and evaluate camera-center positions at both endpoints, including the lever arm. The body-frame target at finite horizon K is `R_world_body(t0).T @ (p_world(t1) - p_world(t0))`; use K=5 (~0.25 s) and K=10 (~0.5 s), matched by timestamps with a recorded tolerance. Inputs may contain the image pair through t1 and only IMU measurements in `[t0,t1]`, with timestamps and masks. Labels are GT-only and must never enter the input vector. The exact cache fields needed and current absence are recorded in `status.json`.

## Bounded next experiment recipe (not run)

1. First add timestamped poses and raw causal IMU streams to the cache or point the builder at an already-local equivalent. Reserve at most 1 GB through `storage/capacity_gate.py` before any materialization; do not download archives for this pilot.
2. Build at most 100 MB of train and validation shards, grouped by flight, storing inputs, both finite-horizon labels, endpoint indices/times, frame/IMU provenance, calibration hash, and per-example flight ID. Keep all windows from one flight in one split. Verify no screen, confirmation, twin, or TEST745 IDs enter training; keep frozen stage-one validation separate from the frozen screen and confirmation cohorts.
3. Compare a causal IMU-only baseline, the adapted A2_L2 CNN with a two-image input, and the lightweight CNN prototype. Use Huber/heteroscedastic loss with per-flight balancing. Do only a loader plus one forward/backward batch smoke until confirmation review is complete.
4. For any later bounded training, report K5 and K10 displacement error by axis, horizontal norm, class, speed, and flight; compare zero-motion/IMU-only baselines; estimate pooled and per-flight bias, per-flight target noise, lag-1 and longer-lag error correlation, and flight-cluster uncertainty. Do not interpret the cached velocity audit as evidence that a 5% target-noise level is learnable: its per-flight world bias is about 0.056–0.065 m/s with lag-1 correlation 0.54–0.55 at 0.25 s.
5. Require independent confirmation and timestamp-aware downstream replay before an efficacy claim. The current `translation_confirmation/status.json` contains an import error (`ModuleNotFoundError: numpy`) despite its `running` label; its confirmation gate is therefore unresolved.

No full training, hidden evaluation, production edit, or upload was performed.
