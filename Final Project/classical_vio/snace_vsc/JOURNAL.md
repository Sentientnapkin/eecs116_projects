# Solution journal

One entry per milestone (a real change to the pipeline, e.g. adding vision or porting to C), with what changed,
why, how to reproduce it and the results. Small tuning steps are folded into their milestone. Each milestone's code
is frozen in `solutions/history/<milestone>/`; the working copy is `solutions/ekf_gp/`.

## Environment

| | |
|---|---|
| viobench | `main` of github.com/jonas-eschmann/viobench, downloaded as a zip on 2026-11-19 (no git, so no commit hash) |
| OS | Windows 11, no WSL |
| Python | 3.13.14 in `.venv` (`python -m venv .venv`, `.venv\Scripts\python -m pip install -e .`) |
| packages | numpy 2.5.5, opencv-python-headless 5.1.0.95, wasmtime 50.0.1, conta 0.0.8, hyperdrone 0.1.10; cmake 4.4.5, ninja 1.13.2 (`.venv\Scripts\python -m pip install cmake ninja`) |
| wasm toolchain | wasi-sdk 34 for Windows (clang 23.1.0): `wasi-sdk-34.0-x86_64-windows.tar.gz` from github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-34, sha256 `cccb5c32…71d8f`, extracted to `build\toolchain\wasi-sdk` |
| data | `viobench.episodes.public`: 10 episodes of 60 s (1200 frames), HyperDrone in ProcTHOR-Train-1, IMU preset x500_fpv_imu (the `DEFAULT_IMU` of `viobench/tools/abi/config.py`), 1 s hover at the start; cached in `~/.cache/conta` |

Metrics: **ATE** = unaligned position RMSE in frame-0 coordinates, mean over episodes with equal weight (the
benchmark's headline). Host runs (`viobench debug`, `scripts/tune_imu.py`) give accuracy only. **Fuel** needs a
`.wasm` and `viobench evaluate`; on Windows only native C/C++ solutions can be built (wasi-sdk), Python ones need Linux.

Private episodes are expected to be harder and to start in flight, so every milestone is also measured with
`--skip 5` (each public episode started 5 s in, ground truth re-referenced to the new first frame).

## Evaluation protocol (from m6 on)

Tuning and scoring on the same 10 episodes invites overfitting, and per-episode ATE spreads 0.4–5 m, so a 10-episode
mean is uncertain by roughly ±0.2–0.3 m. From m6 on, decisions use `scripts/robust_eval.py`:

- 40 windows: each public episode started at 0, 5, 15 and 30 s (starts > 0 are in-flight starts);
- per window: ATE, Sim(3) ATE and scale, error 5 s in (startup offset), rotation error at the end, and with a
  `DEBUG_COV=1` build the NEES of output velocity and position (about 3 when the claimed covariance is honest);
- paired difference between two builds with a 95 % bootstrap interval resampling episodes, per offset and for
  episodes 0–4 vs 5–9 (hold-out check). A change is adopted only if the interval excludes 0 and it has a physical
  reason; settings are derived from data or physics where possible, not swept.

**First use: m6 noise settings (pixel σ 1.5, prior 5) vs the earlier ones (1.0, 3):**

| | B − A | 95 % interval |
|---|---|---|
| all 40 windows | −0.074 m | [−0.233, +0.067], not significant |
| start 0 / 5 / 15 / 30 s | +0.025 / −0.177 / +0.143 / −0.287 m | only 30 s significant |
| episodes 0–4 / 5–9 | −0.219 / +0.071 m | inconsistent halves: overtuning |

The sweep's "−9 %" came mostly from the windows it was tuned on.

**Consistency:** NEES velocity median 12 (m6) / 16 (earlier), position 160 / 344, against an expected ~3: the filter
is overconfident (velocity σ ~2× too small, position ~7–10×).

**Error breakdown (m6):**

| start | ATE | error at 5 s | Sim(3) ATE | scale | rotation at end |
|---|---|---|---|---|---|
| 0 s (hover) | 1.059 | 0.143 | 0.481 | 0.998 | 5.5° |
| 5 s | 1.893 | 1.528 | 0.547 | 1.004 | 4.2° |
| 15 s | 1.994 | 1.092 | 0.576 | 1.113 | 3.6° |
| 30 s | 1.714 | 1.276 | 0.477 | 1.072 | 4.0° |

The shape is good everywhere (~0.5 m after alignment); the in-flight penalty (~0.8 m ATE) is an offset built up in
the first 5 s. Likely cause, a modelling error: both velocity priors are applied as independent measurements at
20 Hz, so the startup prior σ 0.5 m/s acts like σ ≈ 0.1 m/s after one second, pulling an in-flight start toward
"not moving" and making the filter overconfident.

## m7: one physically scaled velocity prior (`history/m7_msckf_c_prior`, working copy `solutions/msckf_c`)

**Change** (`PRIOR_MODE 1`): the startup prior (σ 0.5 m/s until lock-on) and the after-lock prior (σ 5) are replaced
by one prior "speed per axis ~ σ_s, correlated over τ", applied every frame with variance `σ_s² τ / Δt`, so the
frames within one τ carry the information of a single σ_s measurement (before: independent measurements at 20 Hz).
Values are physical bounds, not fitted: σ_s 0.5 m/s per axis (≈ 0.9 m/s total; public flights mean 0.33, max 0.7),
τ 2 s. Pixel σ 1.5 is kept from m6 (not significant either way).

**Selection** (40 windows, offsets 0/5/15/30; paired vs m6, 95 % bootstrap over episodes):

| prior (per-frame σ) | mean ATE | worst | wins | vs m6 | NEES v / p |
|---|---|---|---|---|---|
| m6 (0.5 then 5) | 1.665 | 3.75 | | | 12 / 160 |
| **σ 0.5, τ 2 (3.2)** | **1.389** | **3.48** | 30/40 | **−0.276 [−0.514, −0.080]** | 8 / 84 |
| σ 1, τ 1 (4.5) | 1.418 | 3.45 | 27/40 | −0.247 [−0.544, +0.016] | 8 / 58 |
| σ 1, τ 2 (6.3), the planned value | 1.519 | 4.82 | 26/40 | −0.146 [−0.460, +0.212] | 8 / 46 |
| σ 1, τ 5 (10) | 1.554 | 6.35 | 27/40 | −0.111 [−0.587, +0.338] | 6 / 34 |
| σ 2, τ 2 (12.6) | 1.692 | 9.55 | 26/40 | +0.027 [−0.503, +0.646] | 6 / 31 |

Not flat in prior strength: weaker priors let some in-flight windows diverge, so the filter still relies on the prior
while vision locks on (an open weakness, not tunable away).

**Confirmation on fresh windows** (offsets 10/20/40, not used for the choice; 30 windows):

| | vs m6 | halves 0–4 / 5–9 | worst (m6 5.05) | NEES v / p (m6 17 / 309) |
|---|---|---|---|---|
| **σ 0.5, τ 2 (adopted)** | **−0.304 [−0.487, −0.137]** | −0.322 / −0.286, both significant | 3.99 | 8 / 125 |
| σ 1, τ 1 | −0.385 [−0.646, −0.114] | −0.513 / −0.256 (second n.s.) | 3.97 | 8 / 72 |

Two settings of similar strength both win, so the gain is not one lucky value. σ 0.5, τ 2 was the value committed to
before the confirmation run.

**Results m7** (70 windows, fuel max ~20.8 M, median ~9.6 M; scores on the assumed baselines):

| | m6 | **m7** |
|---|---|---|
| hover start (offset 0) | 1.059 m | **0.749 m** |
| in-flight starts (offsets 5/10/15/20/30/40, mean) | 1.775 m | **1.491 m** |
| score at the in-flight ATE | 3.46 % | **4.04 %** |

The filter is still overconfident (velocity NEES ~8, position ~80–125 vs ~3 expected), and the in-flight startup
offset (~0.7–1.3 m after 5 s) remains the main error.

**Reproduce:**

```powershell
.\scripts\build_variant.ps1 ref_m6 "PRIOR_MODE=0 DEBUG_COV=1"
.\scripts\build_variant.ps1 m7 "DEBUG_COV=1"
.venv\Scripts\python scripts\robust_eval.py build\variant_ref_m6.wasm build\variant_m7.wasm
.venv\Scripts\python scripts\robust_eval.py build\variant_ref_m6.wasm build\variant_m7.wasm --offsets 10 20 40
```

## External check: server-calibrated episodes (held-out, after m7)

Data: `SentientNapkin/viobench-server-calibrated` on the Hugging Face Hub, a third-party draft (licence "other"):
171 generated episodes in the official format, flights calibrated to the course server's reported path lengths
(~60 m vs 18 m public; e.g. median speed 0.85 m/s, p90 1.8 m/s), half of them mid-flight starts. Used only as a
held-out test, never for tuning. `scripts/eval_external.py` downloads in batches of 5, checks sha256 against the
manifest, runs the builds in the sandbox, saves `build/external.json` and deletes the batch.

**First 30 in manifest order** (all hover starts: the manifest lists its 85 hover starts first; identity 4.238 m):

| build | mean ATE | median | worst | fuel max | paired vs m6 [95 %] |
|---|---|---|---|---|---|
| m6 | 0.757 | 0.349 | 7.733 | 21.1 M | |
| **m7** | 0.760 | 0.498 | 8.038 | 21.6 M | +0.003 [−0.089, +0.083], same |
| σ 1, τ 1 | 0.867 | 0.468 | 11.03 | 21.1 M | +0.110 [−0.094, +0.380] |
| σ 1, τ 2 | 1.288 | 0.428 | 23.84 | 21.1 M | +0.531 [−0.100, +1.663] |

- m7 generalizes to the faster flights on hover starts (median < 0.5 m, mean 0.76 m vs identity 4.24, flat fuel);
  m6 and m7 are equal here, consistent with m7's gain coming from in-flight starts.
- Velocity NEES ~3.7 on these flights: close to honest.
- Heavy tail: `fast-106366104_174226329-00` (manifest flag *textureless*, fast flight up to 2.2 m/s) fails for every
  build (m7 8.04 m, identity 6.52 m). Weaker priors make the tail much worse, supporting m7's prior strength.
- Mid-flight starts not yet tested on this set (manifest positions 86–171).

## Submission package (m7, cleaned)

`solutions/submission/solution.c`: the m7 filter only (no research switches, no parked VI init), fully documented;
README alongside. Verified bit-identical to the m7 research build on 4 windows (`scripts/compare_two_wasm.py`: max
difference 0.0). Submission file `dist/gp_msckf.wasm` (70 KB) with its sha256 in `dist/gp_msckf.wasm.sha256`.

Official `viobench evaluate` on the public set: **mean ATE 0.749 m, fuel per frame max 18,982,624** (median 9.59 M,
p99 16.9 M), 10/10 completed, no filled frames.

## Server result (gp_msckf.wasm, submitted 2026-11-20)

12 server episodes, all completed, no filled frames: **mean ATE 3.225 m** (median 1.246), mean Sim(3) ATE 0.735 m,
**fuel per frame max 19,509,501** (median 8.25 M). Flights 39–80 m long (public set: ~18 m).

| episode | ATE | Sim(3) ATE | Sim(3) scale | velocity RMSE | rotation RMSE | distance |
|---|---|---|---|---|---|---|
| 8950399d | **11.279** | 1.859 | **0.490** | 1.303 | 0.137 | 39.5 m |
| cd6dc704 | **8.678** | 1.276 | **0.634** | 1.178 | 0.123 | 58.9 m |
| 89f8c99e | **7.974** | 1.890 | **0.732** | 1.353 | 0.151 | 63.2 m |
| 004c5894 | 2.942 | 1.002 | 0.915 | 0.854 | 0.112 | 72.7 m |
| 21494468 | 2.742 | 1.249 | 0.949 | 0.824 | **0.374** | 80.4 m |
| a61ad08d | 1.573 | 0.295 | 1.017 | 0.327 | 0.091 | 59.5 m |
| e7aa5aee | 0.918 | 0.179 | 0.977 | 0.227 | 0.060 | 74.0 m |
| f7c2546f | 0.742 | 0.250 | 0.989 | 0.149 | 0.044 | 41.5 m |
| 78ed493f | 0.723 | 0.322 | 0.984 | 0.329 | 0.131 | 58.5 m |
| dd7a737e | 0.585 | 0.169 | 1.003 | 0.166 | 0.042 | 61.7 m |
| 1c6e73f3 | 0.272 | 0.170 | 1.016 | 0.080 | 0.024 | 56.9 m |
| 726458d9 | 0.271 | 0.154 | 0.983 | 0.182 | 0.031 | 48.2 m |

- Nine episodes average 1.20 m; three account for 72 % of the summed error. All three **underestimate scale**
  (Sim(3) scale 0.49–0.73) with velocity RMSE 1.2–1.35 m/s: the estimate moves too little, i.e. velocity is pulled
  low. Likely mechanism: when vision constrains velocity weakly (few or short tracks), the velocity prior (σ 0.5 m/s
  per axis) dominates on these faster flights. The local checks did not catch it: public flights are slow, and the
  external set's first 30 episodes (hover starts) gave 0.76 m.
- One episode (21494468) has a large rotation error (0.37 rad RMS) instead.
- Fuel matches local measurements (19.5 M vs 19.0 M max).
- The server episodes are `viobench.episodes.private_stage2` (their hashes are in the package). They are the
  evaluation set and are not to be downloaded or used for development; reproduction must use other data.

## New base: the team's gslv_s3_snace6e1 (2026-11-27)

The team developed gp_msckf further in `Sentientnapkin/eecs116_projects` (history: `reports/GP MSCKF build history
explained.md`, `gen3/agents/{anchors,smallnet}/NOTES.md`). Their best server submission, `gslv_s3_snace6e1.wasm`:
**mean ATE 0.444 m (median 0.411) at 4.03 M peak fuel on the 24 stage-3 episodes.** Source and flags are in
`gen3/preserved_best/`, copied to `solutions/snace6e1/` (`base_sn.c` 41,472 lines, 34,669 of them net weights;
353 compile-time switches; `flags.txt`).

**Rebuild verified:** `.\scripts\build_native.ps1 build\src_snace6e1 -Out build\snace6e1_rebuilt.wasm -Defines
"<flags.txt>"` with `research/single_model/linejac/CMakeLists.txt` (adds `-O3`). The result is byte-identical to the
submitted file except the compiler label in the `producers` section (`clang 23.1.0-wasi-sdk` on their Linux build vs
`23.1.0-rc3` on our Windows wasi-sdk 34, same LLVM commit 895aa2c); SHA-256 of both without that section `ea3a5720…`.
`build_native.ps1` gained `-Defines` for this (passed as `-D` flags in order; a later duplicate wins, as in their
`gen3/agents/anchors/mk.py`).

Note: its stage-3 development used pools and statistics that the team's probe submission derived from the hidden
stage-3 episodes (`eecs116_vio/probe/`); flagged to the user.

## Bias ceiling of snace6e1 (2026-11-27)

Question: would a better bias model (e.g. a learned GP) help? Upper bound: pin the bias states to the true biases.
`scripts/true_bias.py` recovers them from IMU − ground truth (4 s centered average; residuals 0.070 / 0.281 = the
simulator's white noise, so the tables are clean). `scripts/patch_oracle.py` pins `bg` / `ba` every step and zeroes
their covariance (`ORACLE_BIAS=1/2/3`; `=0` builds the original). `scripts/oracle_ceiling.py`: 24 stage-3 validation
flights from `SentientNapkin/viobench-stage3` (roster v3, seed 20261127: 12 room, 6 warehouse, 6 forest; 18 mid-flight,
6 hover), run from frame 0, batches deleted. All 24 complete for every variant, same frame counts.

| variant | ATE | vertical | horizontal | err @ 5 s | Δ vs base, 95 % CI |
|---|---|---|---|---|---|
| base | 0.484 | 0.179 | 0.435 | 0.473 | |
| true gyro bias | 0.412 | 0.164 | 0.361 | 0.484 | −0.072 (−15 %) [−0.149, +0.007] |
| true accel bias | 0.466 | 0.172 | 0.413 | 0.295 | −0.018 (−4 %) [−0.108, +0.064] |
| both | 0.396 | 0.172 | 0.336 | 0.270 | −0.088 (−18 %) [−0.146, −0.032] |

Findings: perfect biases are worth at most ~18 %, and almost all of it is gyro bias acting on horizontal error (tilt →
gravity leaking into horizontal acceleration); vertical error does not move, so it is not bias-driven. True accel bias
fixes the first seconds (err @ 5 s −38 %) but not the flight, and makes rooms worse (+11 %): the filter's `ba` state is
also absorbing unmodelled effects, and pinning it to the physical truth removes that. The true gyro bias is mostly a
constant offset (|b_g| ≤ 0.033 rad/s, drift within a flight ≤ 0.011), so the temporal model (kernel) is not where the
error is; how fast and how well the offset is identified is. A realistic estimator recovers only part of the 18 %.

**Convergence of snace6e1's own bias estimate** (`scripts/bias_convergence.py`: `BIAS_LOG=1` build, which prints the
bias states and their sigma and leaves the estimate unchanged; ATE identical to the ceiling baseline on all 24). Medians
over flights; the reference itself has noise σ/√800 per axis (4 s at 200 Hz): 2.5 mrad/s gyro, 10 mm/s² accel.

| t | gyro: \|true\| / \|err\| (mrad/s) | accel: \|true\| / \|err\| (mm/s²) | tilt error |
|---|---|---|---|
| 1 s | 16.8 / 15.5 | 186 / 56 | 0.76° |
| 2 s | 17.6 / 11.5 | 188 / 32 | 1.02° |
| 5 s | 19.2 / 7.2 | 190 / 20 | 0.98° |
| 10 s | 19.4 / 4.7 | 193 / 22 | 0.63° |
| 20–45 s | ~19 / 4.5–5.3 | ~190 / 16–20 | 0.56–0.74° |

After ~10 s, both biases sit at the reference's own noise floor (per axis ~2 mrad/s and ~7–10 mm/s²), so the
steady-state estimate is already as good as can be measured; the filter's sigma (1.9 mrad/s, 5 mm/s²) is in line once
that floor is counted. Per flight, the mean gyro-bias error does not predict the oracle's gain (Spearman −0.14). What is
left is the first ~5–10 s: the gyro bias is still 40–80 % unidentified (z slowest) and tilt error peaks at ~1°, which
then integrates into horizontal drift. Conclusion: a better GP bias kernel (learned or not) has nothing to gain in steady
state; any bias gain is in faster identification during the first seconds.

**Startup-only oracle** (`ORACLE_UNTIL=10`: true biases for the first 10 s, then handed back to the filter with the
reference's own uncertainty; same 24 flights, Δ vs base with 95 % CI):

| variant | ATE | all | mid-flight (n=18) | hover (n=6) | room / warehouse / forest |
|---|---|---|---|---|---|
| gyro, first 10 s | 0.459 | −5 % [−0.080, +0.034] | +1 % | −19 % | −10 / +1 / −6 % |
| both, first 10 s | 0.422 | −13 % [−0.116, −0.006] | −11 % [−0.117, +0.018] | −17 % | +1 / −20 / −20 % |
| both, whole flight | 0.396 | −18 % | −19 % | −17 % | −20 / −18 / −16 % |

Correction to the inference above: the startup explains most of the combined gain (13 of 18 %), but only a third of
the gyro gain, and none of it for mid-flight starts. The later gyro gain cannot come from a more accurate value (the
estimate is already at the reference's noise floor); it comes from pinning the state (zero covariance), i.e. `bg` is
also absorbing other errors, as `ba` does in rooms. The startup value that matters is mostly the accelerometer bias in
the long, fast warehouse and forest flights. For mid-flight starts (the private-set case), the bound from faster
startup identification is ~11 % and not significant. Bias modelling is a minor lever; the main one is drift per metre
flown (ATE per 100 m path: room 0.63, warehouse 0.68, forest 0.82; Spearman with path length +0.70, exposure +0.19,
FoV −0.11).

**Drift split** (`scripts/drift_split.py`, trajectories kept in `build/stage3/traj/`; the 24 flights are now kept in
`build/stage3/flights/` instead of re-downloaded). Each error source is removed from the estimated trajectory and
the unaligned ATE recomputed (all 24, ATE identical to the ceiling baseline; Δ with 95 % CI):

| removed | ATE | Δ |
|---|---|---|
| nothing | 0.484 (horizontal 0.435, vertical 0.179) | |
| yaw error (the estimate's own, per step) | 0.468 | −3 % [−0.053, +0.022] |
| full attitude error (yaw + tilt) | 0.474 | −2 % [−0.050, +0.031] |
| best constant scale (fitted to the truth: optimistic) | 0.441 | −9 % [−0.075, −0.020] |
| attitude + scale | 0.432 | −11 % [−0.092, −0.011] |

Heading is not the problem (yaw error rms 1.45°, tilt 0.77°), and scale is close to 1 (median 0.995, IQR
0.987–1.026). About 90 % of the error is left after removing both: horizontal 0.376, vertical 0.187. That is a
translation random walk (velocity error wandering and integrating), which grows with distance flown. The levers are
the ones that bound a random walk: features tracked for longer, or persistent landmarks re-observed over many seconds,
not better rotation or bias estimation. (A first per-step along/cross split was dropped: per-step position
corrections projected on a turning basis did not cancel, so its parts exceeded the total.)

**How snace6e1 anchors position, measured** (`scripts/track_stats.py`, `TRACK_LOG=1` build: own per-slot birth
bookkeeping, estimate unchanged, ATE identical on all 24).

Setup: a 10×6 detection grid (≤ 60 tracks); a clone every 4 frames (6 when the depth EMA > 4 m); 8 clones (a
1.6–2.4 s window); at most 10 observations per track. Map (`MAP_MODE=1`): up to 256 fixed points (3-D point plus an
11×11 patch). A point is added when a track with ≥ 5 observations is used, at 0.4–7 m depth. It may be re-observed
after ≥ 5 s, at ≤ 8 m, within 40° of the original viewing direction and a 0.75–1.33 distance ratio. The update uses
its position std (0.1 m + 5 % of depth) as noise; the point is not in the state.

| | room | warehouse | forest |
|---|---|---|---|
| live tracks | 30 | 54 | 59 |
| share older than 1 s / 3 s | 29 % / 1 % | 54 % / 11 % | 46 % / 5 % |
| median age of the oldest live track | 1.9 s | 5.4 s | 4.0 s |
| map updates accepted per minute | 49.5 | 0.5 | 0.7 |

Fuel per frame: median 2.27 M, p95 3.03 M, max 3.59 M; the governor caps it at 3.6 M (`GOV_B`) and charges
tracking and MSCKF rows first. Map tries come out of what is left (150 k each, 1 per frame). The startup net takes the
remainder only until it has been applied, so after startup a median frame leaves ~1.3 M unused.

Reading: the map anchors rooms only. In the warehouse and forest, where two thirds of the error is, it is effectively
off: points are mostly beyond the 7 / 8 m limits, and flights rarely revisit a spot within 40°. There, tracks outlive
the 2.4 s window (11 % > 3 s in the warehouse), and their older observations are dropped. So the information that
would bound the random walk is seen and then discarded. Budget-gated additions cost no peak fuel (the governor keeps
the cap), but they compete with MSCKF rows on busy frames.

**Tried: opening the map to far points** (`solutions/snace_map/solution.c` = base_sn.c with the hard-coded 7 / 8 m
limits as `MAP_DADD` / `MAP_DUSE`, defaults identical to snace6e1; `scripts/compare_s3.py`, 24 flights, Δ vs base):

| build | ATE | Δ, 95 % CI | mid-flight | room / warehouse / forest | peak fuel | map updates/min wh / fo |
|---|---|---|---|---|---|---|
| base | 0.484 | | 0.444 | 0.330 / 0.638 / 0.637 | 3.86 M | 0.5 / 0.7 |
| far (20 / 22 m) | 0.475 | −2 % [−0.046, +0.029] | −4 % | −4 / +2 / −4 % | 3.82 M | 5.7 / 2.3 |
| far + re-use after 2.5 s | 0.466 | −4 % [−0.049, +0.011] | −6 % [−0.062, +0.003] | −8 / −2 / −1 % | 3.99 M | 15.0 / 4.0 |

Not adopted: no significant gain, and the second raises peak fuel by 3.5 %. Mechanism: map tries rose 10–15× in the
warehouse and forest, but few match (forest ~1 %, warehouse ~13 %). The depth limits were not the only barrier;
re-finding a fixed 11×11 half-resolution patch after a viewpoint change fails in those scenes. Even 15 warehouse
updates per minute did not reduce its drift. Meanwhile the same scenes keep live KLT tracks for > 3 s (11 % in the
warehouse). So the next step should use the tracks that already survive (keep them as landmarks while they are
tracked) instead of re-matching patches.

**Tried: wider clone spacing in deep scenes** (`AN_CEF`, clone every N frames while the depth EMA > 4 m; snace6e1
uses 6, a ~2 s window; 8 and 10 give ~2.8 and ~3.5 s, matching the 3–5 s that warehouse/forest tracks live):

| build | ATE | Δ, 95 % CI | mid-flight | warehouse / forest | better on |
|---|---|---|---|---|---|
| AN_CEF 8 | 0.482 | −0 % [−0.058, +0.068] | +2 % | −6 / +4 % | 8/24 |
| AN_CEF 10 | 0.504 | +4 % [−0.034, +0.076] | +7 % [−0.009, +0.077] | −1 / +14 % | 5/24 |

Rooms unchanged (depth below the threshold), peak fuel unchanged. Not adopted: no gain, and 10 is worse (mid-flight
better on 2/18). Spacing clones further apart trades away the short-baseline constraints and update rate for longer
tracks. Stretching the window is not the way to use long tracks; keeping them as landmarks remains the candidate.

**Tried: persistent landmarks in the state** (`scripts/patch_landmarks.py` → `solutions/snace_lmk/solution.c`;
`LMK_N=0` builds the same program as snace6e1). Not built before in the team's code: their estimator report lists
"10–20 persistent landmarks" as untested. Design: `LMK_N` slots of 3 world-position states in the core block (constant
under propagation, clone indexing unchanged). A live track with ≥ 6 observations that reaches the oldest clone is
promoted: its Householder rows split into the usual null-space MSCKF rows and the 3 rows that initialize the
landmark with its cross-covariance (Li–Mourikis delayed initialization, applied after the batch update with the
correction the clones received). At each clone it gets a 2-row update from the current KLT position (1.5 px,
χ² 99 %, governor-charged); it is dropped on track loss, 2 gate failures or 15 s age.

24 flights, `LMK_N=4`: ATE 0.581 vs 0.484, **+20 % [+0.025, +0.181]**, better on 8/24. Rooms −1 %, warehouse
+25 %, forest +38 % (0/6 better). Peak fuel 4.60 M (+19 %); the 12 extra states alone cost +8 % (the governor's fixed
per-operation charges assume the smaller state). Diagnostics on the forest flights:

| variant | forest ATE | Δ |
|---|---|---|
| slots present, never promoted | 0.637 | exactly 0: the state-layout change is neutral |
| promoted, updates with ~0 weight (1000 px) | 0.603 | −5 % (n.s.): initialization is consistent |
| promoted, dropped after 1 s | 0.686 | +8 % (n.s.); mid-flight +31 % |
| full (15 s) | 0.876 | +38 % |

The harm is in the repeated landmark updates and grows with landmark age. It is worst in the forest, neutral in rooms,
which fits frame-to-frame KLT drift on long tracks (the point slides along foliage, and the landmark keeps pulling the
pose toward it). The MSCKF only ever uses ~2 s of a track, so it is far less exposed. Not adopted. Making landmarks
pay would need drift-free re-observation (re-tracking against the patch from when the landmark was created, as the
team's "keyframe-direct re-tracking" idea proposes) and a governor that charges by state size.

**Re-tracking test** (`LMK_RT=1`: at promotion an 11×11 full-resolution patch is saved; each landmark update matches
it by ZNCC within ±3 px of the KLT position (≥ 0.80, parabolic sub-pixel), uses that position and re-seats the track
there; a failed match counts as a gate failure):

| build | ATE | Δ, 95 % CI | room / warehouse / forest | mid-flight | peak fuel |
|---|---|---|---|---|---|
| base | 0.484 | | 0.330 / 0.638 / 0.637 | 0.444 | 3.86 M |
| landmarks, KLT position | 0.581 | +20 % [+0.025, +0.181] | −1 / +25 / +38 % | +9 % | 4.60 M |
| landmarks, re-tracked | 0.483 | −0 % [−0.077, +0.073] | +4 / +3 / −8 % | +3 % | 4.80 M |

The drift explanation is confirmed: re-tracking removes the whole 20 % loss (forest +38 % → −8 %, vertical
0.30 → 0.22 m there). But with clean observations the landmarks still add nothing over the MSCKF on average, and they
cost +24 % peak fuel, so under the area score they are a net loss. Not adopted; the landmark line stops here.
(`solutions/snace_lmk` keeps both switches, default off.)

## Mid-flight start failures (2026-11-27)

**Protocol** (`scripts/startup_trials.py`, the Campos protocol from the team's init report): snace6e1 started every
2.5 s along each of the 24 kept flights, 10 s each (504 starts, 401 moving). A failure = position error > 1 m at 5 s.

**Size:** 7.9 % of all starts (9.0 % of moving ones) fail, spread over 18 of 24 flights. They do not recover (median
1.18 m at 10 s vs 0.27 m) and carry 58 % of the squared 10-s error (mean 10-s ATE 0.458 → 0.364 without them).

**Mechanism, measured step by step:**
- Velocity error at 1 s: failures 1.45 vs 0.47 m/s; velocity has converged by 2 s, but the position offset stays.
- Velocity NEES (`VCOV_LOG` in `scripts/patch_oracle.py`): normal starts are consistent (median 2.4–3.0); failures are
  overconfident (median 11–15 at 1–5 s; 55–68 % above the 95 % bound).
- The startup velocity net is calibrated (`scripts/net_calib.py`, `LC_DEBUG`): z RMS 0.98 / 1.02 / 0.97 per axis, NEES
  mean 2.9, error 0.28 m/s median. It is equally accurate on failures (0.35 vs 0.27 m/s), so failures do not start
  with a bad net prediction.
- After the net update (frame 5–6), the failures' velocity error grows steadily at ~1.6 m/s² for ~1 s, with no jump:
  a gravity-direction error of ~9°.
- Initial attitude (`TILT_LOG`: R0^T z vs the truth): failures start with **16.8° tilt error** (p90 33°) vs 5.0° for
  the rest, against an assumed 8.6° (`MOVE_TILT_STD` 0.15 rad). Tilt is corrected by vision only after ~2 s.
- Over all 504 starts the tilt error is 7.4° per-axis RMS, so the assumed sigma is right on average. But the tail is
  heavy: 14 % of starts are > 15° (32 % of them fail) and 7 % are > 20° (43 % fail).

**Why the accelerometer cannot help:** without rotor drag (as simulated), a quadrotor's specific force is along its
body z axis whatever its attitude, so "tilt from the accelerometer" always reads level. The initial tilt error *is*
the drone's real roll/pitch at the start: small in hover, large when accelerating.

**Tried: honest-tail tilt sigma** (`MOVE_TILT_STD` 0.22 rad, covering the p90): failures 7.9 % → 6.3 %, worst start
4.6 → 4.1 m (moving 2.3 m). Full flights +3 % [−0.045, +0.092], warehouse −9 %, forest +15 %. Not adopted. A 20–30°
error is beyond what a linearized update corrects quickly. The fix needs tilt information at frame 0: vertical
vanishing lines in the first image (rooms, warehouse racks and tree trunks are vertical), or a gravity output from the
startup net (retraining).

**Tried: frame-0 tilt from vertical lines** (`scripts/patch_vvp.py` → `solutions/snace_vvp/solution.c`; `VVP=0`
builds the same program as snace6e1). Method:
- Edge points on the half-resolution first image whose direction is within 45° of the predicted vertical vanishing
  direction.
- RANSAC on edge pairs, within 40° of level, with least-squares refinement.
- Accepted only with ≥ 30 inliers, ≥ 15 % of the candidates agreeing (`VVP_FRAC`), and left- and right-half
  vanishing points within 3° of each other (`VVP_SPLIT`).
- A 2-row tilt update at σ 3° (the measured per-axis RMS of accepted vanishing points) with the χ² 99.9 % gate.

`VVP_FRAC` was read off the data (inlier fraction < 0.15: 86 % forest, 27 % > 10° error; ≥ 0.15: 2–4 %).

Tilt accuracy, first version (no split check): initial tilt error median 5.5° → 2.2°, p90 17.6° → 11.9°. Rooms
7.9° → 2.1°, warehouse 4.5° → 1.2°, forest 4.0° → 5.0° (worse: clutter), hence `VVP_FRAC`. With the split check the
measurement fires on 40 % of starts (forest 2 %), and only 3 of 202 accepted are off by > 10°.

| build (final rules) | failed starts, 504 / fresh 480 | 24-flight ATE | Δ, 95 % CI | mid-flight | peak fuel |
|---|---|---|---|---|---|
| snace6e1 | 7.9 % / 9.0 % | 0.484 | | | 3.86 M |
| VVP, 64 hyp, ≤ 512 edges | 5.4 % / 6.5 % | 0.440 | −9 % [−0.113, +0.019] | −12 % | 3.88 M |
| VVP, 32 hyp, ≤ 384 edges | 6.2 % / 6.2 % | 0.408 | **−16 % [−0.144, −0.022]** | −19 % | 3.83 M |

The two search sizes differ only in random sampling, yet differ by 7 points on the flights. Which starts a rare wrong
vanishing point hits is luck, so the −16 % should not be taken at face value. The remaining risk is a catastrophic tail:
2 of ~980 starts (both warehouse) go to 18–20 m at 5 s (snace6e1's worst: 4.7 m). Both are wrong vanishing points
(26.5° and 36° "corrections" when the true tilt was small). Long ceiling beams, corrugated panels and floor-tile lines
form bundles of near-parallel image lines tilted 25–35°, consistent with a vanishing direction along the bundle. They
span the image (the split check passes) and outnumber the few real columns (the agreement rule passes). The
true initial tilt reaches p95 23°, p99 31.5°, max 38°, so a magnitude cap cannot separate them. One such episode in
the private set's 24 would add ~0.8 m to the mean ATE. Not adopted while this tail exists.

**Soft update** (`VVP_SOFT`: σ = max(3°, k × the proposed correction), so a large correction moves the tilt only
partly and leaves room for vision to revise it):

| build | failed starts, 504 / fresh 480 | worst start, 504 / fresh | 24-flight ATE | Δ, 95 % CI | mid-flight | peak fuel |
|---|---|---|---|---|---|---|
| snace6e1 | 7.9 % / 9.0 % | 4.6 / 4.7 m | 0.484 | | | 3.86 M |
| k 0.3, 64 hyp | 6.5 % / **6.0 %** | **2.8 / 2.8 m** | 0.444 | −8 % [−0.102, +0.019] | −11 % | 3.88 M |
| k 0.5, 64 hyp | 6.5 % / 6.5 % | 2.8 / 2.8 m | 0.454 | −6 % [−0.085, +0.022] | −8 % | 3.88 M |
| k 0.5, 32 hyp | 6.9 % / 6.7 % | 8.7 / 2.8 m | 0.422 | −13 % [−0.114, −0.020] | −14 % | 3.83 M |

With k 0.3 and the full search, the catastrophic tail is gone on both grids: the worst start is now *better* than
snace6e1's. On the fresh grid it fixes 14 failed starts and breaks none (mean 10-s ATE 0.447 → 0.400, −11 %); on the
original grid it fixes 12 and breaks 5. On the 24 flights: 7 better (0.78 → 0.26, 0.98 → 0.67, 0.65 → 0.38,
0.73 → 0.57), 13 unchanged (no vanishing point accepted), 4 worse (largest 0.48 → 0.75 and 0.38 → 0.58). Mean −8 %,
not significant on 24 flights. Peak fuel +0.6 %. The cheaper search still produced one 8.7 m start, so the full
search is the safer choice. Candidate: `VVP=1 VVP_SOFT=0.3` (defaults otherwise).

## In-flight levers after the start (2026-11-27)

**Tilt ceiling on snace6e1** (`scripts/oracle_tilt.py`, `ORACLE_TILT`: true world-up in body axes with white noise,
assumed = actual): ±2° every 10 frames −6 % [−0.108, +0.049]; ±1° every 10 frames −8 %; ±2° every 2 frames −9 %
[−0.134, +0.037]; each better on only 12–13 of 24 flights. Vertical error drops (0.179 → 0.127 m), horizontal barely
moves. The team's tilt oracle (−31 % every frame) was on an older baseline without the Manhattan line constraints.
snace6e1 already has good tilt, so a periodic in-flight vanishing point is not worth its fuel; not built.

**Velocity-net re-anchor weighting** (`scripts/reanchor_calib.py`, `LCV_LOG_ON` in `scripts/patch_oracle.py`). Over
the 1,976 periodic re-anchors (every 10 frames) on the 24 flights:
- error 0.27 m/s median; z RMS against the net's own sigma 0.97 / 1.00 / 1.01 (calibrated);
- lag-1 correlation of successive errors ~0.3, so the consistent inflation is calibration × √((1+ρ)/(1−ρ)) ≈ 1.35,
  while snace6e1 uses `LV_PSCALE` = 3 (5× too little weight in variance).

With `LV_PSCALE=1.35`: 24 flights −3 % [−0.054, +0.029]; fresh starts 9.0 % → 6.0 % failed; peak fuel +4.5 %. The
small full-flight gain despite calibration: the net's errors overlap with the MSCKF's information (same images),
unlike the team's white-noise oracle.

**Combination** (`VVP=1 VVP_SOFT=0.3 LV_PSCALE=1.35`, `solutions/snace_vvp`):

| build | 24-flight ATE | Δ, 95 % CI | better on | fresh starts failed | worst fresh start | p90 @ 5 s | peak fuel |
|---|---|---|---|---|---|---|---|
| snace6e1 | 0.484 | | | 9.0 % | 4.71 m | 0.90 m | 3.86 M |
| combination | 0.440 | −9 % [−0.106, +0.014] | 14/24 | **3.3 %** | **2.68 m** | **0.65 m** | **3.72 M** |

On the fresh grid, failed starts drop by 63 %, the worst start and the p90 improve, and peak fuel is lower. The
full-flight mean is −9 %, not significant on 24 flights (rooms −11 %, warehouse −11 %, forest −5 %, mid-flight
−10 %). Both settings are derived from measurements (the vanishing-point sigma from its error spread, the re-anchor
scale from calibration and correlation), not swept.

**Would retraining the velocity net pay? Realistic ceiling** (`scripts/oracle_net.py`, `ORACLE_NET=pct` in
`scripts/patch_oracle.py`). Every applied net prediction keeps its real error structure (correlation with the images,
the MSCKF and time), scaled: mu ← v_true + f (mu − v_true), sd ← f sd. Re-weighting `LV_PSCALE=1.35` in all builds;
f = 1 reproduces that build exactly (identical on all 24 flights). 24 flights:

| net error | velocity error | ATE | Δ vs snace6e1, 95 % CI | better on |
|---|---|---|---|---|
| f 1.00 (today) | 0.27 m/s | 0.471 | −3 % [−0.056, +0.029] | 13/24 |
| f 0.75 | 0.20 m/s | 0.463 | −4 % [−0.126, +0.083] | 13/24 |
| f 0.50 | 0.135 m/s | 0.439 | −9 % [−0.130, +0.040] | 14/24 |
| f 0.25 | 0.07 m/s | 0.365 | **−25 % [−0.199, −0.045]** | 15/24 |

A significant gain needs a net about 4× more accurate (~0.07 m/s); halving the error gives −9 % (n.s.). The team's
own scaling found a 7× more expensive net no more accurate (0.32 vs 0.35 m/s direct error), and distillation gained
~0.01. So retraining the same design cannot reach this; only a different velocity source could, and none at 4× is in
sight. (The fresh-start trials of these builds are invalid and discarded: the truth table is indexed from frame 0 of
the flight, while the trials start mid-flight.)

(Checked and ruled out: a blur-induced time offset. The official generator stamps each frame at mid-exposure,
`"timestamp": "mid_exposure"`, so blur adds no timing error.)

## Depth is the lever (2026-11-27)

**Depth ceilings on snace6e1** (`scripts/oracle_depth.py`, C in `scripts/oracle_depth_c.py`, `DEPTH_ORACLE=p`).
- Each point feature is triangulated with the TRUE camera poses of its observing clones (clone → frame map).
- Its true depth in the newest clone, with p % white noise (assumed = actual), is appended as one row before the
  null-space elimination.
- The default build of this source is byte-different (one row larger buffers) but gives identical ATE on all 24.

Floor heights per flight come from a first pass (lowest 10 cm height bin with ≥ 3 % of the near, < 6 m, features).
They are plausible in rooms and the warehouse (0.5–3.7 m below the start, 7–37 % of features); the forest ground is not
a reliable plane (3 of 6 without a floor).

| true depth injected | ATE | Δ, 95 % CI | better on | room / warehouse / forest |
|---|---|---|---|---|
| all features, 10 % | 0.323 | −33 % [−0.251, −0.082] | 21/24 | −10 / −53 / −37 % |
| all features, 20 % | 0.364 | −25 % [−0.197, −0.054] | 18/24 | −16 / −31 / −27 % |
| near (< 4 m), 10 % | 0.376 | −22 % [−0.180, −0.049] | 19/24 | −5 / −38 / −24 % |
| far (≥ 4 m), 10 % | 0.395 | −18 % [−0.147, −0.035] | 15/24 | −2 / −27 / −26 % |
| floor features only, 10 % | 0.425 | −12 % [−0.106, −0.020] | 17/24 | −5 / −19 / −13 % |

Depth is the one large lever left, unlike tilt (≤ 9 %) and velocity (needs a 4× better net). It sits mostly in the
warehouse and forest, it is spread over near and far features (53 % of tracks are ≥ 4 m), and it tolerates 20 %
error. Caveat: these oracles use independent noise. A real depth source has correlated errors; the team found a shared
20 % scale error harmful, and the velocity test showed that real error structure shrinks oracle gains. A
floor-plane constraint keeps its main error (the floor height) as a filter state, so that correlation is modelled
rather than ignored. Its ceiling is −12 % (warehouse −19 %).

**Tried: floor-plane constraint** (`scripts/patch_floor.py` → `solutions/snace_floor/solution.c`; `FLOOR=0` builds
the same program as snace6e1). Design:
- A floor-height state in the core block (+5 padding), constant under propagation.
- Initialization from ≥ 60 triangulated points below the camera within 6 m: the lowest 10 cm bin with ≥ 5 % of them,
  σ 0.15 m.
- A plane row p_z − h = 0 (σ 3 cm) appended to each floor feature before elimination. The floor column joins the
  feature's column list, and the batch compression starts at the floor column.

| build | ATE | Δ, 95 % CI | better on | peak fuel |
|---|---|---|---|---|
| floor alone | 0.494 | +2 % [−0.029, +0.046] | 9/24 | 4.19 M |
| floor + VVP/re-weighting combination | 0.459 | −5 % (combination alone −9 %) | 10/24 | 4.12 M |

Diagnosis (`FLR_DBG`, estimated vs true height above the floor):
- Rooms initialize within 3–9 s, but 8 of 12 floors are 0.5–1.9 m off, while the floor sigma collapses to 2–3 cm.
- The warehouse initializes late (17–55 s) or never (2 of 6), with one floor 6 m off.

The floor points triangulated from the short window carry tens of percent depth error, so the lowest populated
height bin is not the floor; the filter then becomes confidently wrong about it. Not adopted. A working version needs
a reliable floor height first (e.g. a plane fit over many seconds of points with a consistency check and
re-initialization). Even then its ceiling is the −12 % floor oracle, and realistically a fraction of it.

**Floor initialization fixed, constraint still harmful.** Every wrong room floor had been too *high* (0.5–1.9 m):
textured furniture tops outnumber plain floors, so the most populated low bin was furniture. New initialization:
- the LOWEST 10 cm bin with ≥ 8 candidates within 4 m, refined by the median within ±0.15 m, sigma from the MAD;
- candidates kept after init; ≥ 8 of the last 64 lying > 0.3 m below the floor ("nothing is below the floor") forces
  a re-init.

Rooms now come within ±0.17 m on 9 of 12 (was 4); the warehouse still initializes late or never (drone 3–5 m up). But:

| build | ATE | Δ, 95 % CI | better on | peak fuel |
|---|---|---|---|---|
| floor (fixed init), σ 3 cm | 0.550 | **+14 % [+0.013, +0.136]** | 6/24 | 4.31 M |
| floor (fixed init), σ 10 cm | 0.522 | +8 % [+0.002, +0.099] | 5/24 | 4.35 M |
| floor + combination | 0.446 | −8 % (combination alone −9 %) | 15/24 | 4.00 M |

The damage does not follow the floor error: rooms with a correct floor (0.00, −0.05, −0.08 m) got worse; one at −0.17 m
went 0.30 → 0.99 m; the three still 0.6–0.75 m off barely changed. Loosening the plane noise reduces the harm but does
not turn it into a gain, and the forest (uneven ground) gets +20 %. The structure assumption, applied through noisy
short-window triangulations and an imperfect floor/non-floor classification, injects more error than the depth it
supplies. Not adopted; the floor line stops here (`solutions/snace_floor`, default off).

## Learned depth net: accuracy target (2026-11-27)

**Net-like depth oracle** (`DOR_SCALE` in `scripts/oracle_depth_c.py`). Each image gets a shared log-scale error
(deterministic per flight and frame) times 15 % per-feature noise. The filter is told only the total sigma a calibrated
net would report, as if independent, since it cannot model the shared part. 24 flights:

| per-image scale error (per-feature 15 %) | ATE | Δ, 95 % CI | better on | room / warehouse / forest |
|---|---|---|---|---|
| 0 % | 0.375 | −22 % [−0.195, −0.027] | 16/24 | +2 / −43 / −26 % |
| 5 % | 0.399 | −18 % [−0.173, −0.006] | 16/24 | −1 / −33 / −20 % |
| 10 % | 0.399 | −18 % [−0.166, −0.011] | 16/24 | 0 / −27 / −25 % |
| 20 % | 0.433 | −11 % [−0.115, +0.011] | 15/24 | −11 / −10 / −11 % |

Target for a depth net: per-feature error ≲ 15 % and per-image scale error ≤ 10 % → about −18 % ATE (warehouse and
forest; rooms gain little). At 20 % scale error the gain halves and is not significant. Caveat: real net errors also
correlate with image content (texture, distance), which this oracle does not model.

Resources: this laptop has an RTX 2060 (6 GB), 15 GB RAM. Stage-3 train split (`SentientNapkin/viobench-stage3`):
9,904 v3 flights (4,904 room / 2,500 warehouse / 2,500 forest), 102 of them in the probe-matched twin sets (to be
excluded). 404 training shards of 25 flights (320×240 gray JPEG + IMU + ground truth), ~0.64 GB each, 259 GB in all; a
subset of ~40 shards (~1,000 flights, ~26 GB) is enough to start.

**Tried first: classical long-baseline depth** (`scripts/patch_lbdepth.py` → `solutions/snace_lb/solution.c`; `LBD=0`
builds the same program as snace6e1). Mechanism:
- Each track slot keeps its last 16 observations; window poses are archived when they leave the window.
- When a live track is taken for an update with ≥ 2 observations older than the window, it is triangulated over its
  whole history.
- Its depth in the newest clone enters as one row before elimination, with σ from geometry (d²σ_pix/B) and pose drift
  (1 % of the camera travel, over B), inflated ×2 for reused observations; used only if σ/d < 0.3.
- Optionally, the row is rejected if the history's reprojection RMS exceeds `LB_RMAX` (a drifting track).

| build | ATE | Δ, 95 % CI | better on | room / warehouse / forest |
|---|---|---|---|---|
| no consistency check | 0.685 | +42 % [+0.058, +0.363] | 9/24 | +2 / +65 / +60 % |
| reprojection RMS ≤ 1 px | 0.534 | +10 % [+0.000, +0.103] | 8/24 | +1 / +25 / +6 % |
| reprojection RMS ≤ 2 px | 0.572 | +18 % [−0.036, +0.235] | 12/24 | **−12 %** / +31 / +37 % |

Rooms can gain (−12 %, significant with the 2 px check). But the warehouse and forest, where depth is worth the most,
get much worse. The long-baseline depth is computed from the filter's own past pose estimates, so it carries exactly
the drift it is meant to correct, as a correlated, biased depth error (the shared-scale case the oracle shows to be
harmful). Far features amplify it most. Not adopted. The depth that helps in the oracle is independent of the
trajectory: of classical sources, only a structural prior gives that (the floor failed). A single-image depth
estimate (a net) is independent of the trajectory by construction, which is the real argument for the learned
route.

## Remaining non-learned levers (2026-11-27)

**Tracking noise, measured** (`DOR_LOG` reprojection residuals of each feature's GT-triangulated point with the true
poses, corrected for the 3 fitted dof; 36,490 features on the 24 flights). Per-coordinate noise for the typical
feature is 0.30 px (pooled with the worst 10 % trimmed 0.43 px; all 1.77 px: a heavy tail). Rooms / warehouse /
forest trimmed 0.46 / 0.28 / 0.55 px; exposure < 10 ms → ≥ 40 ms trimmed 0.30 → 0.60 px. The filter assumes 1.5 px for
every feature: a blanket outlier margin that under-weights good features 3–5× in sigma.

- Global `PIXEL_STD` 1.0 / 0.75 / 0.5: +10 / +6 / −1 %, erratic per scene (warehouse up to −27 %, rooms up to +39 %):
  the heavy tail.
- Self-calibrated (`scripts/patch_scgate.py`, `SC_GATE=1`, `PIXEL_STD = FC_RMAX = σ_in`). snace6e1 already
  down-weights a feature by its own triangulation residual (`FC_RMAX_ON=3`), but gated it with the fixed sigma first;
  now the gate uses the same per-feature σ_eff = max(σ_in, residual). σ_in 0.45: rooms −16 %, warehouse −25 %, forest
  +39 % (4 of 6 worse). σ_in 0.6: −3 % overall.
- Adaptive σ_in (`SC_ADAPT`: 1.1 × running median of the residuals): +13 %, warehouse blow-ups. Not used.

**On top of the start combination (`VVP=1 VVP_SOFT=0.3 LV_PSCALE=1.35`)**, the self-calibrated noise works. σ_in
0.6 px is the largest per-scene inlier noise measured (forest 0.55), so it is honest in every scene. The combination's
start robustness stops the tighter noise from diverging.

| build | ATE | Δ vs snace6e1, 95 % CI | better on | room / warehouse / forest | vertical | peak fuel |
|---|---|---|---|---|---|---|
| combination | 0.440 | −9 % [−0.105, +0.016] | 14/24 | −11 / −11 / −5 % | 0.147 | 3.72 M |
| combination + σ_in 0.45 | 0.466 | −4 % | 14/24 | −19 / −11 / +20 % | 0.128 | 3.87 M |
| **combination + σ_in 0.6** | **0.407** | **−16 % [−0.150, −0.007]** | **16/24** | **−23 / −17 / −7 %** | **0.128** | 3.93 M |

Fresh starts (480): failed 9.0 % → 3.8 %, worst 4.71 → 2.59 m, median error at 5 s 0.27 → 0.19 m.

**Other levers on top of that base, all rejected:**
- 10 window poses: +10 %, 4.73 M. 12 window poses: +36 %, 5.44 M.
- A 12×8 feature grid: +9 %.
- A second update iteration: +6 %, 5.60 M.
- Re-anchors every 5 frames: identical results; the setting does not change behaviour.

**New best non-learned build**: snace6e1's flags + `VVP=1 VVP_SOFT=0.3 LV_PSCALE=1.35 SC_GATE=1 PIXEL_STD=0.6
FC_RMAX=0.6`, from `solutions/snace_sc/solution.c` (= snace_vvp + the scgate patch; all switches off builds
snace6e1).

## Tools

| script | what it does |
|---|---|
| `scripts/synthetic_check.py` | solutions on the analytic scenes of `tests/vio_scene.py` (noisy IMU, known biases); no download |
| `scripts/tune_imu.py` | settings sweep of an IMU-only solution on the public episodes, frames not decoded; `--skip S` for in-flight starts, `--solution DIR` picks the version, identity printed as reference |
| `scripts/build_native.ps1` | Windows replacement for `runtime/native/build.sh`: C/C++ solution directory → `build\<name>.wasm` with wasi-sdk (no OpenCV) |

Fuel, the benchmark's way (works on Windows for native solutions):

```powershell
.\scripts\build_native.ps1 <solution dir>                    # -> build\<name>.wasm
.venv\Scripts\viobench check build\<name>.wasm               # a few synthetic frames: errors, fuel per step
.venv\Scripts\viobench evaluate build\<name>.wasm -o build\report-<name>   # all 10 public episodes: ATE + fuel/frame
```

`viobench` prints a `PermissionError ... stderr.txt` traceback on Windows when it cleans up a temp folder; it is
harmless (the results are unaffected).

## m0: baselines (repo examples)

```powershell
.venv\Scripts\viobench debug viobench\solution\examples\python\minimal
.venv\Scripts\viobench debug viobench\solution\examples\python\dead_reckoning
.venv\Scripts\viobench debug viobench\solution\examples\python\klt_imu --max-episodes 1
```

| solution | mean ATE, normal start | mean ATE, `--skip 5` | Sim(3) ATE | documented fuel/frame |
|---|---|---|---|---|
| identity (`minimal`) | 4.892 m | 5.066 m | 2.7–4.3 m | 0.09 M |
| `dead_reckoning` | 7.329 m | – | 0.8–2.4 m | 4.0 M |
| `klt_imu` | episode 0 only: 482.3 m (scale blow-up) | – | 2.0 m | 50–130 M, p95 500 M |

Per-episode identity ATE: 7.78 8.44 2.81 5.66 3.36 3.88 5.63 3.81 3.78 3.78.

Toolchain check: `cpp_minimal` built with `scripts/build_native.ps1` and evaluated on episode 0 gives ATE 7.780 m
(identical to the Python identity) at **113 fuel/frame**, flat. The examples README's "2.2 M, reads every pixel once"
is stale: the current `solution.cpp` never reads the frame.

## m1: IMU-only error-state EKF with GP bias states (`history/m1_imu_ekf`)

**Pipeline.** Error-state EKF, 18 error states `[dθ, dv, dp, db_g, db_a, dθ0]` (local angle errors; `dθ0` is a
clone of the frame-0 orientation so the output stays relative to frame 0 while tilt is refined).

1. *Init (frame 0)*: roll/pitch from the mean specific force of the first IMU window (world z = up, world yaw = body
   yaw: gauge), `p = 0`, `v = 0` with σ 1 m/s, biases 0 with the GP prior variance `max²/3` (uniform initial bias).
2. *Propagate (every IMU sample)*: bias-corrected strapdown integration; `P ← F P Fᵀ + Q`.
3. *GP bias prior*: kernel `σ0² + σ_rw² min(t, t')` (constant + Wiener), i.e. a random-walk state with
   `Q_b = σ_rw² · 200 · dt` (random walk read as per-sample std); option `BIAS_KERNEL = "ou"` (Matérn-½,
   `b' = e^(-dt/τ) b`, `Q = σ0²(1 - e^(-2dt/τ))`).
4. *Updates (every frame, χ² gate at 99 %, Joseph form)*:
   - tilt: `mean(f) = R_hatᵀ(-g) + b_a`, σ 1 m/s² (approximate: a quadrotor's accelerometer measures thrust);
   - weak velocity prior `v ~ N(0, 3²)` per frame (bounds IMU-only drift);
   - ZUPT in the opening phase: implemented but **off** (`USE_ZUPT = False`), see below.
5. *Output*: `T_c0_ck = T_cam_imu · [R0ᵀR, R0ᵀp] · T_imu_cam`; twist in camera axes with the lever arm.

**Reproduce:** `.venv\Scripts\python scripts\tune_imu.py --solution solutions\history\m1_imu_ekf` (and `--skip 5`).

**Results** (mean ATE over 10 episodes):

| | normal start | in-flight start (`--skip 5`) |
|---|---|---|
| identity | 4.892 m | 5.066 m |
| **m1** | **4.892 m** | **5.064 m** |
| with opening-phase ZUPT | 4.939 m | 5.279 m (up to +0.97 m on one episode) |
| without velocity prior | 9.660 m | 8.919 m |
| other settings (tilt σ, OU kernel, random-walk units, prior σ 1–6) | 4.887–4.896 m | 5.062–5.070 m |

The ZUPT recovers the gyro bias well on synthetic data (error 0.021 → 0.005 rad/s in 2 s) but pins the velocity to
0 when an episode starts in flight, so it is off.

**Conclusion.** IMU-only, velocity is unobservable: the filter lands exactly at identity's ATE, at more fuel, so m1
adds no frontier area by itself. Its bias and covariance machinery is the backbone for vision.

### Why IMU-only cannot beat identity (analysis after m1)

- *Scoring* (`scripts/score.py`, the server's `area_gains`): the ATE axis spans ~8.7 log-units, fuel ~24; a point at
  identity's ATE gains nothing, so ATE is the lever (e.g. 2 m @ 0.12 M ≈ 5 % of the box, 0.5 m @ 1 M ≈ 11 %).
- *No rotor drag* (`scripts/analyze_drag.py`): body x/y specific force is pure bias + white noise (corr with body
  velocity < 0.08), so the accelerometer gives no velocity information; it does measure b_a,xy directly.
- *Oracle drift* (`scripts/imu_limits.py`): true start state and true biases, pure integration: 0.04 m after 1 s,
  1–2 m after 5 s, 4–8 m after 10 s, 37–74 m after 30 s (½·a·t², a ≈ 0.08 m/s²). Over 60 s the best IMU-only
  position estimate is "near the start", which is identity.
- *Bias random walk*: measured drift (0.020 rad/s peak-to-peak with 2 s smoothing) is mostly smoothing noise; it fits
  the per-√s (density) reading of the config, not the per-sample one. To switch when vision lands.
- *Sweep* of the thrust model (`USE_THRUST_MODEL`), velocity prior σ 0.5–3 m/s and a position prior σ 3–10 m:
  every variant 4.889–4.894 m (normal start) and 5.064–5.069 m (`--skip 5`), i.e. no change.
- *Trajectory prior* (`scripts/trajectory_prior.py`): flights have no consistent direction relative to frame 0
  (mean final position [-0.08, 0.03, 0.93] m, spread [3.3, 0.3, 4.8] m; altitude is held, vertical RMS 0.3–0.7 m).
  Predicting the mean trajectory of the other episodes, scaled ×0.25, gives 4.835 m leave-one-out (−1.2 %), with
  per-episode swings of ±0.5 m: too small and too dataset-specific to use.
- *Fuel*: shaving the filter's 0.12 M changes nothing while its ATE equals identity's (zero area at any fuel), and
  is negligible next to vision later.

## m2: m1 ported to C (`history/m2_imu_ekf_c`, working copy `solutions/ekf_gp_c`)

**Change.** The m1 filter (ZUPT off) in plain C: fixed-size arrays, `T_cam_imu` read from the config with a minimal
JSON scan, nothing allocated after `init`. Two fuel optimizations, both exact:

- *propagation*: `F` is the identity except five 3×3 blocks (`TH-TH = dRᵀ`, `TH-BG = -dt I`, `V-TH = -dt R[a]×`,
  `V-BA = -dt R`, `P-V = dt I`), so `F P Fᵀ` is done as a row pass and a column pass over the TH, V, P blocks only;
- *update*: `P ← P - K (P Hᵀ)ᵀ` over the nonzero columns of `H`, upper triangle mirrored, instead of the dense
  Joseph form. The dense code stays behind `-DDENSE_COVARIANCE`.

**Reproduce:**

```powershell
.\scripts\build_native.ps1 solutions\history\m2_imu_ekf_c
.venv\Scripts\python scripts\compare_wasm.py build\m2_imu_ekf_c.wasm solutions\history\m1_imu_ekf --episodes 2
.venv\Scripts\viobench evaluate build\m2_imu_ekf_c.wasm
```

**Results.** Matches the Python m1 frame by frame (max difference 1e-13 over 2 episodes). `viobench evaluate`,
10 public episodes:

| | mean ATE | fuel/frame max (median) |
|---|---|---|
| identity (`cpp_minimal`) | 4.892 m | 113 |
| m2, dense port | 4.892 m | 700,643 (700,521) |
| **m2** | **4.892 m** | **122,466 (122,344)** |

Fuel is flat (p99 = max). Per-episode ATE 7.78 8.44 2.80 5.66 3.35 3.88 5.63 3.81 3.78 3.78; rotation error 7.5–35.6°.

**Conclusion.** The filter backbone costs ~0.12 M fuel/frame, negligible next to vision (OpenVINS: 33 M). As a
submission it sits at identity's ATE with 1,000× its fuel, i.e. strictly worse than identity: the gain has to come
from vision. Rotation error (up to 36°) is the first thing to watch once vision feeds in velocity.

## m3: visual-inertial MSCKF, Python prototype (`history/m3_msckf_py`, working copy `solutions/msckf`)

**Image data first** (`scripts/track_stats.py`, OpenCV KLT at 320×240): corners are plentiful (80 of 80 every
frame) despite large plain walls; the lens is very wide (fx 97–123 px, ~117° horizontal, varies per episode);
tracks: median 2–5 frames but 22–30 % live past 20 frames; translational parallax (rotation removed with ground
truth) 0.4–0.5 px after 1 frame, 3–4 px after 10, 5–7 px after 20. So two-frame methods (klt_imu) see only noise,
and the estimator needs a ~1 s window.

**Pipeline** (on top of m1's error-state EKF with GP bias states):

1. *Tracking*: gray image, pyramidal KLT (15×15, 3 levels), forward-backward check (0.5 px), topped up to 60
   corners per frame (`goodFeaturesToTrack`, quality 0.01, min distance 10 px).
2. *Clones*: every 4 frames the IMU pose (R, p) is cloned into the state (6 error dims, covariance augmented with
   `J = [I on dθ; I on dp]`); 6 clones kept (24 frames ≈ 1.2 s). Only clone-frame observations are stored.
3. *MSCKF update*: a feature with ≥ 3 clone observations is used once, when its track ends or when its oldest clone
   leaves the window: linear triangulation (ray-matrix eigenvalue check) + 3 Gauss-Newton steps, depth 0.2–40 m;
   residuals `z - π(R_cᵀ(p_f - p_c))` (σ 1 px), Jacobians `∂/∂dθ_c = Jπ R_bcᵀ [R_cᵀ(p_f - p_c)]×`,
   `∂/∂dp_c = -Jπ R_bcᵀ R_cᵀ`; projected onto the left null space of the feature Jacobian (QR); per-feature χ² gate
   (95 %, Wilson-Hilferty); one stacked update, QR-compressed when taller than the state.
4. *Vision ZUPT*: at each clone, median de-rotated disparity (gyro rotation) of features seen in the last two clones;
   below 0.4 px → `v = 0` (σ 0.02 m/s). Cannot fire in steady flight, unlike an IMU ZUPT.
5. *Backbone changes*: bias random walk per √s, thrust model on (body x/y specific force = b_a,xy), gravity tilt
   update off; velocity prior σ 3 m/s, and σ 0.5 m/s until vision has locked on (100 features used).

**Development steps** (mean ATE over the 10 public episodes; `scripts/eval_vision.py`, timeline in
`scripts/diagnose.py`):

| step | normal start | in-flight (`--skip 5`) | finding |
|---|---|---|---|
| identity | 4.892 | 5.066 | |
| first prototype | 3.462 (7/10 < identity) | 3.801 | without the velocity prior it diverges (750 m) |
| + vision ZUPT | 1.916 (10/10) | 2.848 | the opening hover gave no parallax, velocity drifted 0.43 m/s in 1 s, then every feature failed triangulation (893 of 893) |
| triangulation cutoff 1e-3 → 1e-6 | **1.061** (10/10) | 2.715 (9/10) | 1e-3 rejected ~75 % of tracks on this wide lens (2,000 failures vs 700 used per episode); 1e-7 = 1e-6 |
| + initial velocity prior σ 0.5 until lock | 1.201 (10/10) | **2.205** (10/10) | in flight the accelerometer gives no tilt (it points along thrust), velocity drifted to 3 m/s before vision locked, leaving a 5 m offset |

Tried and not kept: no velocity prior (diverges on 3–6 episodes), velocity prior σ 10 (1.37 / 3.25 m), 10 clones
(5.35 m), initial tilt σ 0.1 (2.45–2.61 m in flight).

**Reproduce:** `.venv\Scripts\python scripts\eval_vision.py --solution solutions\history\m3_msckf_py` and `... --skip 5`.

**Fuel: not measured** (Python solutions cannot be built on Windows). Estimate for a C port of this exact design:
20–35 M at the worst frame, dominated by KLT (forward-backward, 4 levels, 15×15) and the batched update every 4th
frame (max-fuel spike). Planned reductions for the C port: no forward-backward check, 1–2 pyramid levels with a
gyro-predicted start, 9×9 window, corner detection only in empty grid cells, updates spread over frames.

**Open:** in-flight starts still cost ~1 m more than hover starts; a closed-form visual-inertial initialization
(velocity and gravity from the first ~1 s) is the proper fix.

*Parked after m3:* a closed-form VI initialization (linear in v0 and g, features eliminated by Schur complements;
`USE_VI_INIT`, off in `solutions/msckf`). Checked against ground truth (`scripts/check_vi_init.py`) and a
synthetic unit test (`scripts/test_vi_init_synthetic.py`): exact on noise-free data, but the linear ray equations
are biased toward zero scale under pixel noise (0.1 px: |v0| 0.46 → 0.03 m/s); refining on the image reprojection
error is the fix, left unfinished (the public episodes all start from a hover). The private set is expected to start
in flight, so m3's startup velocity prior stays.

## m4: m3 in C (`history/m4_msckf_c`, working copy `solutions/msckf_c`)

**Change.** The m3 filter, unchanged, in C without OpenCV. Own image front end:

- gray `(77 R + 150 G + 29 B + 128) >> 8`; 3-level pyramid of 2×2 means;
- pyramidal inverse-compositional KLT (translation), 11×11 window, ≤ 10 iterations per level, start at the
  gyro-predicted position (`K R_rel K⁻¹`), drop if mean |I − T| > 25 or the template Hessian is weak; **no**
  forward-backward check (compile switch `KLT_FB`; the MSCKF χ² gate handles outliers);
- Shi-Tomasi (3×3 block of central differences) on a 10×6 grid, one feature per cell (≤ 60), scored only in empty
  cells at stride 2, threshold 1000 (≈ OpenCV quality 0.01 on these frames: per-frame best corner 93k–104k);
- MSCKF exactly as m3: null-space projection by 3 Householder reflections on `[Hf | Hx | r]`, per-feature χ²,
  stacked update QR-compressed to the state size, `P ← P − (HP)ᵀ S⁻¹ HP`.

One porting bug found with on-stderr counters (`scripts/diagnose_wasm.py`): the triangulation Gauss-Newton used
`Jπ R_wc` instead of `Jπ R_wcᵀ`, which made the updates push velocity to 1–4 m/s (episode 0: 28 m error after 30 s).

**Reproduce:**

```powershell
.\scripts\build_native.ps1 solutions\history\m4_msckf_c
.venv\Scripts\python scripts\eval_wasm.py build\m4_msckf_c.wasm            # sandbox, same fuel metering as evaluate
.venv\Scripts\python scripts\eval_wasm.py build\m4_msckf_c.wasm --skip 5   # in-flight start
```

**Results** (10 public episodes, fuel from the sandbox):

| | mean ATE | worst | fuel/frame max | median | p99 |
|---|---|---|---|---|---|
| normal start | **0.988 m** (identity 4.892) | 2.260 | 55.3 M | 14.4 M | ~41 M |
| in-flight (`--skip 5`) | **2.434 m** (identity 5.066) | 5.192 | 56.1 M | 14.5 M | ~41 M |

All 10 episodes beat identity in both. Score (`scripts/score.py` logic, assumed Python baselines): 4.7 % of the box
at the normal-start ATE, 2.0 % at the in-flight ATE.

**Where the fuel goes:** ~14 M every frame, nearly all KLT (60 features × 3 levels; the template alone takes 605
bilinear samples per feature-level, and every sample recomputes its integer position and weights); every 4th frame
(clone) adds ~30–40 M for the MSCKF batch (gating `H0 P H0ᵀ` per feature, QR compression of a few hundred rows,
a 60-dimensional update). The max-fuel metric is set by the clone frames.

## m5: fuel cuts on m4 (`history/m5_msckf_c_fuel`, working copy `solutions/msckf_c`)

**Profile first** (`scripts/profile_fuel.ps1`: builds with components switched off via `PROFILE_SKIP`, fuel from
`scripts/fuel_stats.py` on the first 30 s of episode 0): clone frames 30.8 M median / 52.8 M max, other frames
11.2 M; the MSCKF batch adds 19.5 M median (up to 41 M) on clone frames, KLT ~8.3 M per frame, the rest ~2.8 M.

**Changes** (in order; episode-0 fuel per frame, median / max):

| change | median | max | exact? |
|---|---|---|---|
| m4 | ~14 M | 52.8 M | |
| KLT: one bilinear patch read per template (gradients by differences inside it) and constant weights per iteration | | | yes |
| MSCKF spread over frames (`SPREAD_UPDATES`): ended tracks every frame (≤ 20), tracks about to lose the oldest clone in thirds on the 3 frames before it leaves; QR compression and update restricted to the clone columns (the rows are zero on the core) | 14.0 M | 22.5 M | yes (same estimator, processed earlier) |
| per-feature gating over the observing clones' columns only | 13.9 M | 22.3 M | yes |
| tracker: 2 pyramid levels, 9×9 window, ≤ 5 iterations, 0.1 px stop on the coarse level | **9.4 M** | **18.7 M** | no |

Tried, not kept: per-frame cap of 8 ended tracks (no effect: fewer end per frame); 5 clones (max 14.8 M; see below).
Variants are built with `scripts/build_variant.ps1 <name> "DEFINE=value ..."`.

**Results** (10 public episodes, sandbox fuel; score with the server's area code against the assumed Python
baselines identity 0.09 M / 4.892 m and dead_reckoning 4 M / 7.329 m):

| | normal start | in-flight (`--skip 5`), worst | fuel max | median | score (in-flight ATE) |
|---|---|---|---|---|---|
| m4 | 0.988 m | 2.434 m, 5.19 | 56.1 M | 14.5 M | 2.04 % |
| exact changes only (3 levels, 11×11) | **0.907 m** | 2.127 m, 3.51 | 24.5 M | 14.0 M | |
| **m5** (fast tracker, 6 clones) | 1.034 m | **2.070 m, 3.11** | 20.2 M | 9.6 M | **2.94 %** |
| fast tracker, 5 clones | 1.067 m | 2.143 m, 4.49 | 15.4 M | 9.0 M | 2.93 % |

Spreading the updates also improved accuracy (tracks are used as soon as they end, at fresher linearization points).
m5 keeps 6 clones: the same score as 5 clones with a clearly better worst case, which matters for a harder private
set. With the in-flight priority, m5 trades 0.13 m at normal starts for the best in-flight ATE and the least fuel.

**Reproduce:**

```powershell
.\scripts\build_native.ps1 solutions\history\m5_msckf_c_fuel
.venv\Scripts\python scripts\eval_wasm.py build\m5_msckf_c_fuel.wasm --skip 5
.venv\Scripts\python scripts\eval_wasm.py build\m5_msckf_c_fuel.wasm
```

**Remaining fuel** (~9.4 M median): KLT ~5 M, gray/pyramid/detection/IMU ~2.8 M, MSCKF updates the rest; the max
(~19–20 M) comes from frames that process the third of tracks leaving the window.

## m6: noise tuning; VI initialization tried in C and left off (`history/m6_msckf_c_tuned`)

**Why these levers:** the score's exchange rate at m5's in-flight point (server area code): halving ATE +2.36
points, halving fuel +0.28; doubling fuel pays for itself at about a 9–10 % ATE reduction.

**Noise sweep** (`scripts/sweep.ps1`, compile-time variants, in-flight start, reference m5 2.070 m):

| setting | mean ATE | worst |
|---|---|---|
| pixel σ 0.5 / 0.7 / 1.0 / **1.5** / 2.0 px | 2.370 / 2.063 / 2.070 / **1.875** / 2.015 | 4.34 / 3.45 / 3.11 / 3.65 / 3.89 |
| velocity prior after lock-on σ 2 / 3 / **5** m/s | 2.017 / 2.070 / **1.926** | 3.49 / 3.11 / **2.92** |
| χ² gate 95 % → 99 % | 2.024 | 4.00 |
| startup velocity prior σ 0.3 / 1.0 (0.5 kept) | 2.417 / 2.066 | |
| lock-on after 300 features (100 kept) | 2.060 | |
| **pixel σ 1.5 + velocity prior 5** | **1.893** | **2.90** |
| + χ² 99 % / pixel σ 2.0 + prior 5 / pixel 1.5 + prior 8 | 2.016 / 1.986 / 2.007 | |

A larger pixel σ helps: the filter was overconfident in single tracks. The combination is kept for its worst case.

**VI initialization** (for in-flight starts):

- *Python* (`solutions/msckf`, `USE_VI_INIT`): the refinement now uses variable projection (each inverse depth
  re-fitted by 1-D Gauss-Newton at every candidate v0/g; LM steps accepted only if that cost drops). Synthetic test
  (`scripts/test_vi_init_synthetic.py`): v0 error 0.04 m/s and gravity 0.10° at 0.3 px noise (linear only:
  0.50 m/s, 1.4°). Real data (`scripts/check_vi_init.py`): no longer biased toward zero (estimates 0.08–0.58 vs true
  0.10–0.56 m/s) but 0.06–0.30 m/s and ~1° error. End-to-end in-flight: **1.875 m with vs 2.205 m without**.
  Reference copy: `history/m6_msckf_c_tuned/python_vi_init_reference/solution.py`.
- *C* (`USE_VI_INIT`, off by default): window records per track, preintegration with `∂α/∂b_a`, linear 9×9 solve
  with a b_a prior, reprojection refinement on ≤ 30 longest tracks at every 2nd frame (camera poses precomputed per
  solve: an attempt costs ~18–20 M, first version 33–36 M). It rarely succeeds on the first window (episode 2:
  accepted at 4.8 s instead of 1.2 s; earlier attempts diverge). Not caused by tracker outliers (same with
  `KLT_FB=1`) nor by size (same with 60 tracks, every frame, 15 iterations); a capped robust cost made it worse
  (from v0 = 0 every feature looks like an outlier). Most likely the C tracks: ~30 tracks last ≥ 8 frames in the
  window vs ~65 with OpenCV. End-to-end in C:

| C build | in-flight | normal start | fuel max |
|---|---|---|---|
| **VI init off (m6)** | **1.893 m** | 1.059 m | **19.5 M** |
| VI init on | 1.933 m | 1.013 m | 24.8 M |

**Results m6** (10 public episodes, sandbox fuel): in-flight **1.893 m** (worst 2.90), normal start **1.059 m**
(worst 1.69), fuel max 19.5 M, median 9.7 M. Score on the assumed baselines: **3.26 %** at the in-flight ATE
(m5 2.94 %), 5.27 % at the normal-start ATE.

**Reproduce:**

```powershell
.\scripts\build_native.ps1 solutions\history\m6_msckf_c_tuned
.venv\Scripts\python scripts\eval_wasm.py build\m6_msckf_c_tuned.wasm --skip 5
.venv\Scripts\python scripts\eval_wasm.py build\m6_msckf_c_tuned.wasm
```

**Re-validated with the robust protocol (below): the noise tuning is not a significant improvement.**

**Open:** the in-flight gap (1.89 vs 1.06 m) remains. Longer, cleaner C tracks for the VI window (e.g. more
features during the first seconds, or the forward-backward check only until initialized) are the likely way to make
the C VI init match Python's.

**Packaged** as `solutions/submission_vsc/` (source with every setting fixed at the top, the team's CMakeLists, README)
and `dist/snace_vsc.wasm` (451,774 bytes, sha256 `3f6ba021c3d89992d279606cdf6ad7980bb9535b6b9cf25109dadaa0864714ae`).
A rebuild from the package folder reproduces that sha; the program equals the evaluated build (stripped sha
`f91264ea…`). Public episodes (10, from 5 s): mean ATE 0.887 → 0.810 m vs snace6e1, worst 1.96 → 2.46 m, peak fuel
3.81 → 3.77 M.

**Server result (snace_vsc, stage 3, 24 hidden episodes, 2026-11-28):** mean ATE **0.391 m** (snace6e1 0.444), median
**0.337 m** (0.411), sim3 ATE mean 0.206 m, peak fuel/frame **3.83 M** (4.03 M), mean fuel/frame 2.38 M. 24/24
completed, no failures, no filled frames. Mean ATE −12 %, median −18 %, peak fuel −5 %. This is in line with the local
estimate (−16 % on 24 validation flights), so the measured settings carried over to the hidden set.

## After the server result: headroom, fuel budget, kernels (2026-11-28)

**Depth headroom on snace_vsc** (`OD_SOURCE`/`OD_EXTRA` in `scripts/oracle_depth.py`; the default build of that source
matches snace_vsc exactly on all 24): ideal depth (10 % per feature) 0.313 m, −23 % vs snace_vsc; net-like depth (15 %
per feature + 10 % per-image scale) 0.336 m, **−17 % vs snace_vsc** [rooms −22 %, warehouse −25 %, forest −7 %
relative to snace_vsc]. A depth net is still worth roughly a sixth of the error on top of the new build.

**Lower fuel budget** (`GOV_B` on the packaged source): 3.2 / 3.0 / 2.8 M give ATE 0.438 / 0.490 / 0.473 m (snace_vsc
0.407), but peak fuel only drops to 3.72 M, the same for all three: the peak frames are not the governed ones. Under the
score (log-log area; at this point 1 % ATE is worth about 3 % fuel), a 5 % fuel cut for 8–20 % more ATE is a loss. Not
adopted.

**Fuel profile** (`scripts/fuel_profile.py`: `env.mark` stage markers with host fuel readings, as the team's NSPROF;
9 flights, 10,791 frames). Peak frames (top 1 %, ~3.35 M) vs the median frame (2.38 M):

| stage | median frame | top 1 % frames | share of top |
|---|---|---|---|
| EKF covariance update (P) | 670 k | 1,470 k | 43.8 % |
| per-feature rows, elimination, gate | 308 k | 672 k | 20.0 % |
| KLT tracking | 356 k | 336 k | 10.0 % |
| pyramid | 245 k | 235 k | 7.0 % |
| detection + map | 204 k | 199 k | 5.9 % |
| covariance propagation + IMU measurements | 187 k | 187 k | 5.6 % |
| velocity net | 137 k | 88 k | 2.6 % |
| edge tracking | 245 k | 70 k | 2.1 % |
| other | | | 3 % |

Bit-exact kernel savings: every exact switch in snace6e1 is already on (`F_UPD`, `F_UPD2`, `F_QR`, `F_GATE`, `F_GATE2`,
`F_EXT`, `F_EXT2`, `F_PYR`, `F_DET`, `F_MIRV`, `F_CLONEV`, `F_REUSE`, `LJ_FWD`, `LJ_CHOL`, `KLT_INT`, `MAP_ZI`, ...).
The covariance update computes only the upper triangle with a bit-identical mirror (`F_UPD2` + `F_MIRV`), 4 × 6
register-blocked f64x2 SIMD, restricted to the observing clones' columns; the gain solve and the per-feature
elimination are vectorised the same way. No bit-exact restructuring with a material saving is left. Real fuel cuts in
the 64 % that is the update path would need non-exact arithmetic (f32, fewer or cheaper rows), which changes ATE and
would need the full protocol.

**Step 3, blur-aware base noise: not built.** Candidate blur measures from the first second of images (fine/coarse
gradient-energy ratio, Laplacian/gradient energy, raw gradient energy) correlate only −0.19 / −0.27 / −0.33 with the
true exposure: scene texture and motion dominate (`build/stage3/blur_metrics.json`). The premise also fails on the
data: with the start fixes, rooms (the sharpest scenes) are better at σ_in 0.6 px (0.253 m) than at 0.45 px (0.266 m),
so a lower base noise for sharp episodes has no measured upside.

**Step 4, forward-backward check every frame (`FB_PERIOD=1` on snace_vsc): not adopted.** On the 24 flights ATE
0.407 → 0.375 m, −8 % [−0.102, +0.022], better on only 10/24 (rooms +4 %, 3/12; warehouse −17 %, 3/6; forest −10 %,
4/6), peak fuel +1.6 %. On 480 fresh starts, no difference: 10-s ATE −0.002 m [−0.014, +0.010], better on 49 %; the
warehouse, its largest full-flight gain, is worse there (39 % better). Consistent with chance.

**Last-minute candidate** `dist/snace_vsc_fb1.wasm` (sha256 `6f209719…6404`, `solutions/submission_vsc_fb1/`):
snace_vsc + `FB_PERIOD 1`. No other measured change beat snace_vsc on ATE and fuel; peak-fuel frames are governed update
frames (23/24 flights; one first frame at 3.72 M), so no fuel cut leaves ATE unchanged.

**Server result, snace_vsc_fb1 (2026-11-28):** mean ATE 0.418 m (snace_vsc 0.391, +7 %), median 0.345 m (0.337), peak
fuel/frame 3.80 M (3.83 M), 24/24 completed. Worse: the local −8 % was chance, as the neutral fresh-start result
suggested. snace_vsc remains the best submission.
