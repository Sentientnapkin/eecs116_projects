# snace_vsc residual motion pilot

Production source is `Final Project/classical_vio/snace_vsc/solution.c`
at 13c4df32. Keep depth disabled and preserve production source and WASM.
Use the existing workstation and the 600 GB local dataset cap. Never
open the designated final test split or reuse confirmation assets for
training. Report exclusions and no hidden submissions.

## Shared dataset boundary

One compact NPZ shard per flight with rows in chronological order.
Start on consecutive nonoverlapping K5 windows and a roughly 768-flight
stratified training draw. Declare exact train and validation scene
assets in a manifest before fitting. Keep evaluation archives separate
and reuse cached metadata/source archives.

- `anchor_ns`, `endpoint_ns`: int64 camera exposures, relative to episode origin.
- `global_features`: float32 [N,F]; use a JSON ordered feature list, plus an
  optional `global_mask` matching its shape for unavailable features.
- `prior_body_m`: float32 [N,4,3], ordered production, constant velocity, IMU,
  A2. `prior_mask`: [N,4]. First slot is mandatory. Other inputs unavailable
  at the emission point are masked, with stored zeros for missing values.
- `R_anchor_to_ref`: float32 [N,3,3], estimated anchor-body to the production
  initial camera reference. `gt_delta_ref_m`: float32 [N,3], interpolated body
  displacement in that reference using the truth initial camera transform
  offline. This target is never a feature. Body residual supervision can
  use `R_anchor_to_ref.T @ gt_delta_ref_m - prior_body_m[:,0]`.
- `tracks`: optional float32 [N,S,T] ordered in a JSON feature list plus
  `track_mask` [N,S]. Retain causal track statistics from production.
- `images`: optional [N,2,H,W] uint8 grayscale, anchor and endpoint. Use
  separate companion shards if it saves I/O. Collect only as needed.
- Models return meters in anchor-body axes, with an optional log-scale
  plane. Adaptation controls are separate bounded multipliers on existing
  filter noise or weighting settings. Export the exact feature names,
  normalization and layer/checkpoint conventions with each model.

Keep the shared first placement immediately after vision and before the
remaining A2 work. Do not include later same-frame A2 outputs. Capture
a staged feature receipt where possible. Use fixed timestamps for
nonoverlapping accumulation, disallow crossing gaps, and score from
0.25 to 20 s in common axes. A 10 s training horizon requires at least
40 adjacent K5 intervals per sequence.

## Work directories

- `dataset/` owns the instrumented production replay, dataset manifest and exporters.
- `global_models/` owns global residual MLP, motion mixture, and learned filter adaptation.
- `visual_temporal/` owns sparse set, temporal, and lightweight image pilots.
- `learning/` owns loader, normalization, multi-horizon losses, trainer and shared reports.
- `wasm/` owns representative C/WASM kernels and verified fuel measurements.
- `integration/` owns early trajectory feedback/replay and frozen epoch-74 comparison.

Run heavy work as bounded restartable scripts on the workstation.
GPU 7 is training translation. At kickoff GPUs 3/5 were free. Assign
pilot trainer slots across GPUs 3/5, checking actual availability again
at launch. CPU has 192 available logical processors. Start ingestion
at 8 workers and scale using measured decode, network, and evaluator
throughput. Avoid duplicating archives and prevent competing long jobs
on the same data locks. Keep existing jobs intact.

Essential preflight is exposure and frame-convention checks, matched
depth-off instrumentation parity, and a tiny training sanity check.
Start training every architecture as soon as compatible pilot shards
are ready. Pilot loss combines 0.25, 0.5, 1, 2, 5 and 10 s normalized
robust terms. Record paired full-flight ATE as early as possible, state
exactly when a test is output-only or host-injected, and measure
standalone kernels separately from integrated peak frame fuel.
