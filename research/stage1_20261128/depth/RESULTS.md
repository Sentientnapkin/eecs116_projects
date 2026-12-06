# Stage1 renderer depth diagnostic (bounded pilot)

## Executed

GPU 5 was checked at 0 MiB used and protected by `/tmp/stage1_20261128_gpu5.lock`. Re-rendered three cached validation episodes, one per setting class (room, warehouse, forest), 20 frames each at 160x120. Outputs use only 2.9 MB. No model training, ATE sweep, downloads, holdout, or baseline mutation. The outputs are in `out/`; scripts are `validate_reprojection.py` and `sample_tracks.py`.

The renderer produced float32 metric depth in optical-axis z (invalid pixels `inf`), float RGB, camera intrinsics, world-camera extrinsics, and timestamps. Valid depth fractions: room 1.000, warehouse 1.000, forest 0.9253. K has pixel-center principal point (79.5,59.5); the stored 160x120 intrinsics are the source K scaled by 0.25 with center-preserving formula `c'=(c+0.5)*s-0.5`. Timestamp labels are sharp mid-exposure renders at the episode camera timestamps. Prior i5 full-resolution checks independently established depth as optical-axis z (ray-length depth was inconsistent) and depth/pose/backward-flow reprojection median error 5e-5–4e-4 px, p95 <7e-4 px; mid-exposure timing matched best at zero offset, with 5 ms shifts sharply reducing image NCC. The copied/re-rendered room NPZ fields (`depth`, `rgb`, `K`, `T_wc`, `timestamps`) are byte-identical to the prior overnight output.

Feature tracking on the rendered RGB frames followed by nearest-pixel depth lookup found 5,664 source-depth samples across the three episodes; valid fraction along these tracks was 100% in room/warehouse and 94.4% median per pair in forest. These are samples from sparse frame pairs (selected source timestamps span the episode), not dense frame-to-frame optical flow. Projection checks across those pairs produce 86.3% room, 85.5% warehouse, and 33.7% forest median target-depth agreement within `max(3 cm, 1% z)` among projected valid target samples. Forest's longer baseline and occlusion/undersampling make this a weak visibility sanity check; it does not invalidate the independent full-resolution flow test.

Prior cache audit located `/gen3/research/overnight_20261127/depth`: 20 flights x 20 frames, 10 train and 10 validation, class counts 4 room / 3 warehouse / 3 forest in each split, 27 MB total NPZ. Train files had source SHA verified and were removed after rendering. This task re-rendered one cached validation flight per class and did not fetch any data.

## Integration boundary

The current `r4_strong_oracle.c` `OR_DEP` hook is GT-pose triangulated depth: it obtains `dt` from triangulated point `g` in the first clone's camera and injects scalar noise. It does not sample the renderer. A renderer-backed measurement needs a per-frame depth lookup at the tracked anchor pixel, using actual frame id, feature coordinates mapped through the resize intrinsics, valid/visibility gating, and a declared measurement variance. The current output is 160x120; full-resolution rendering or a reviewed pixel-center mapping is needed before tying it to full-resolution estimator tracks. The local-clone port has the applicable frame hooks per root; no integration edits were made here.

No ATE experiment was run. Remaining gate: implement renderer lookup plus measurement covariance in an isolated source/build, verify `OR=0` and `OR=1, OR_DEP_ON=0` per-flight identity against current baseline, then test independent injected depth errors at 0/10/20% and a shared scale shift ±10% while separately changing covariance. This is pending until the feature/frame hookup and baseline parity proof are present.

## Reproduction

From the workspace root, re-render commands use the i5 harness with `CUDA_VISIBLE_DEVICES=5`, `HYPERLUX_CACHE_DIR=$PWD/research/stage1_20261128/s1depthbuilds/cache`, `CONTA_CACHE=/data/backups/rganapa/Sebastian/gen/conta`, and the existing sim11 virtualenv. For each episode:

```bash
cd /data/backups/rganapa/Sebastian/gen3/research/i5
python -u depth_smoke.py /data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-ro-9300005.zip /data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/depth/out
python -u depth_smoke.py /data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-wa-9300300.zip /data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/depth/out
python -u depth_smoke.py /data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-fo-9300452.zip /data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/depth/out
```

All three invocations were run under the GPU 5 flock, with the environment above and `OMP_NUM_THREADS=4`. Then run `python research/stage1_20261128/depth/sample_tracks.py` and `python research/stage1_20261128/depth/validate_reprojection.py` using the sim11 Python environment.

## Full-flight fixed-clone track/depth join (continuation)

A full warehouse flight (`s3v3va-wa-9300300`, the same episode used by the fixed-clone trace) was rendered depth-only at 320x240 for all 1,200 camera timestamps. The compressed archive is 41,599,795 bytes; all pixels were finite and positive. It stores float16 optical-axis z, a valid mask, scaled K, state-frame camera poses `T_wc` for every frame, frame indices, and timestamps (0.035–59.985 s). The pixel-center K is `fx=fy=178.9075429943`, `cx=159.5`, `cy=119.5`. Renderer runtime was 72.85 s including 32.91 s scene load. There were no dataset downloads. `s1depthbuilds/cache` is a private 593 MB build cache; a symlink at `depth/cache` preserves the CMake path baked into that cache.

I added a diagnostic-only `DEPTH_TRACE=1` build from a copy of the fixed-clone source and exact `r4_clone_control` flags, with one trace line for each observation in a successful point MSCKF feature. The trace records the raw clone frame, update frame, track slot, observed native pixel, and triangulated camera z from the filter's current pose. It does not alter the filter update and uses no GT correspondences. The fixed-clone `ORC` log reports 203 clones added, zero clone/frame map mismatches, and zero missing-clone selections. Joining those actual observation pixels to the renderer labels with 640x480→320x240 pixel-center mapping yielded 8,811/8,811 valid nearest-depth samples. A conservative local-smoothness gate (all four neighbors valid and 2x2 spread <= max(3 cm, 1% z)) accepts 5,705 samples (64.75%); all others should be rejected or use an explicit edge-aware measurement model. The sample CSV preserves each raw lookup and the gate. Filter triangulation residuals against renderer depth have wide tails; they include filter pose error and are not a calibrated sensor-noise estimate.

The trace-only `OR=1` build has the same full ATE as the frozen current baseline on this same flight: 0.8866927699066314 m (exact equality). The existing fixed-clone runner's `OR=0` build hash gate equals the baseline SHA `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`; its active-off pilot was exact 1/1. The same-flight identity for the new trace build proves the added export logging is inert.

No filter depth update was added. The current harness gives the Wasm guest RGB/IMU only; it has no renderer-depth input channel. Correctly adding a depth row requires passing the episode depth per frame, gating invalid/discontinuous neighborhoods, whitening that row by a separate variance, and including it in the feature nuisance-state elimination (the existing `feature_rows` QR projects out the landmark using pixel rows only). Simply replacing triangulated z would discard covariance and be unsound. A candidate depth row is `r_z = z_render(u,v) - e3^T R_wc^T (p_f - p_wc)`, with the corresponding clone pose and landmark Jacobians appended before QR; whiten by the depth standard deviation independently from `PIXEL_STD`. A first-order candidate for lookup uncertainty combines the measured local depth slope over the half-resolution pixel footprint with float16 quantization, but that needs a calibrated replay before use. Therefore no depth ATE sweep is authorized by the evidence so far; next work is an explicit diagnostic input channel and a covariance-aware QR extension, followed by OR0/off parity checks and the requested controlled independent-error/shared-scale arms.

Files: `out/s3v3va-wa-9300300_depth320.npz` and metadata; `track_depth_trace.txt`; `track_depth_samples.csv`; `track_depth_join_summary.json`; trace-only source/build and evaluator logs under `builds/` and `runs/`. Reproduce depth with `render_full_depth.py` and the cached warehouse zip under GPU5 flock; reproduce trace build/join with `prepare_track_trace.py`, `build_and_trace.py`, then `join_tracks_depth.py`.


## Fixed-clone renderer measurement experiment (2026-11-28)

The input obstacle was removed with a private diagnostic lookup atlas embedded into a local Wasm build. Renderer optical-axis z is sampled at each feature's actual reference clone frame and tracked pixel (640x480 to 320x240 pixel-center mapping), and invalid/discontinuous neighborhoods miss the lookup. A whitened scalar depth residual row is appended alongside the original visual pixel rows before the existing landmark-nuisance QR elimination. It includes analytic landmark and reference-clone pose Jacobians; the row variance is `sigma_z=max(0.10*z, 5 mm)` separately from pixel noise. If the combined innovation gate rejects the update, the code retries the original visual-only feature update. Track selection and visual rows are not deliberately modified. The analytic depth Jacobians match finite differences to about 1.3e-10 and projected QR information agrees with the explicit nuisance Schur complement to about 2.7e-15 (`depth_row_math_check.json`).

Correctness gates passed before the depth runs: `OR=0` compile-out output hash exactly matches the baseline (`1a169f...b1b8`); `OR=1, DEPTH_USE=0` hash exactly matches the fixed-clone control (`f81316...9aa0`). On the three frozen screen flights, trace-only active-off ATE is identical to the matching anchor score row; use the episode-indexed rows in `screen3_trace_status.json` (not the first row, which is the forest episode due lexical ordering). Renderer labels were generated for one cached flight per class at 320x240: room 55,599,466 bytes, warehouse 60,493,969 bytes, forest 124,827,985 bytes (240,921,420 bytes total). A linear 24-flight estimate is about 1.93 GB; no 24-flight render was launched.

Finite10% depth-row results did not pass the ATE gate:

| Frozen episode | Visual anchor ATE (m) | Finite10 ATE (m) | Delta (m) | Lookup hits / rows applied / gate fallback |
|---|---:|---:|---:|---:|
| Room `9300005` | 0.25119 | 0.44705 | +0.19585 | 789 / 500 / 289 |
| Warehouse `9300305` | 0.38626 | 1.05440 | +0.66814 | 12 / 6 / 6 |
| Forest `9300457` | 0.31793 | 0.49915 | +0.18122 | 95 / 41 / 54 |

The primary experiment limitation is the sparse label transport: the embedded per-flight atlas only contains neighborhoods around the visual baseline trace pixels, while a depth-enabled run changes its candidate tracks and pixel locations. Thus the active estimator gets only 12/1,802 lookup hits in warehouse and 95/1,510 in forest (versus room 789/1,240); those low-coverage ATEs are invalid for judging a full renderer-depth measurement. Room lookup is materially higher but still regresses. This does not establish that correct dense depth is intrinsically harmful; it establishes that this sparse static atlas cannot support a changed estimator trajectory. The next valid design must perform bilinear metric-Z lookup at the current tracked pixel for each reference frame from the full renderer depth image (masking invalid and discontinuity neighborhoods), with bounded compressed per-flight delivery inside the private guest or an equivalent internal channel. Avoid compiling the full uncompressed image as a C initializer; use a compact embedded binary/table decoded once, and check Wasm memory/size. Do not proceed to 24 until that channel and all-pixel projection validity are audited. The separate variance arm (near-hard), independent injected error 0/10/20%, and shared scale +/-10% experiments were deliberately stopped after the ATE gate failed. The 9300300 warehouse plumbing flight also regressed (baseline 0.88669 m, finite10 0.94077 m, near-hard1 0.92066 m). No 24-flight screen, training, downloads, holdout evaluation, or baseline modification occurred.

## Reproduction paths

- Renderer outputs and metadata: `out/*_depth320.npz` and `.json`.
- Three-class trace and episode-matched baseline check: `run_screen3_trace.py`, output `screen3_trace_status.json`, traces `track_depth_trace_s3v3va-*.txt`.
- One-class-per-flight embedded atlas and finite10 runs: `run_screen3_finite.py`, output `screen3_finite10_runs.json` and `depth_measurement_status.json`.
- Source integration: `patch_depth_source.py` writes `builds/r4_depth_oracle.c`; per-episode builds and tables are under `builds/variants/screen3_*`.
- Standalone math validation: `depth_row_math_check.py` -> `depth_row_math_check.json`.

This is an unresolved diagnostic, not a Stage1 completion claim. Next gate is to explain and fix the active-atlas/track divergence and update acceptance before any noise or 24-flight experiment.
