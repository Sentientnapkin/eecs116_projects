# snace_vsc

A VIOBench stage-3 submission built on the team's best build, **gslv_s3_snace6e1** (itself a descendant of our
gp_msckf GP + EKF/MSCKF pipeline). It adds three changes. Each was measured before it was adopted, and each setting
comes from a measurement rather than a parameter search.

- `solution.c`: the full source, with every build setting fixed at the top (no `-D` flags needed). The first block
  reproduces snace6e1's `flags.txt`; the second block is the change. Turning the second block off (`VVP 0`,
  `SC_GATE 0`, `LV_PSCALE 3.0`, `PIXEL_STD 1.5`, `FC_RMAX 1.0`) builds snace6e1 again.
- `CMakeLists.txt`: the team's build file (`-O3`).
- `snace_vsc.wasm`, sha256 `3f6ba021c3d89992d279606cdf6ad7980bb9535b6b9cf25109dadaa0864714ae`
  (wasi-sdk 34 on Windows).

Build: wasi-sdk with this folder's CMakeLists.txt (the team build file, `-O3`); from the viobench project,
`.\scripts\build_native.ps1 <this folder> -Out snace_vsc.wasm` reproduces the sha256 above.

## What changed and why

**1. Frame-0 tilt from vertical lines** (`VVP 1`, `VVP_SOFT 0.3`). At a mid-flight start, snace6e1 reads tilt off the
accelerometer as if the drone were level. A drag-free quadrotor's specific force points along its own body axis, so
the initial tilt error equals the drone's real roll/pitch: median 17° on the starts that failed. On the first frame,
the change finds the vertical vanishing point:
- edges roughly towards the predicted vertical direction;
- RANSAC on edge pairs, with least-squares refinement;
- accepted only with ≥ 15 % of the candidates agreeing and the left and right image halves agreeing within 3°.

It updates the tilt with σ = max(3°, 0.3 × the proposed correction). 3° is the measured per-axis RMS of accepted
vanishing points; the size-scaled part keeps a rare wrong vanishing point (ceiling or floor line bundles in the
warehouse) from locking in.

**2. Velocity-net re-anchor weighting** (`LV_PSCALE 1.35`). The net's periodic re-anchors (every 10 frames) are
calibrated in flight: z RMS 0.97–1.01 over 1,976 re-anchors. Successive errors correlate at ρ ≈ 0.3, so the consistent
sigma inflation is √((1+ρ)/(1−ρ)) ≈ 1.35; snace6e1 used 3.

**3. Self-calibrated feature noise** (`SC_GATE 1`, `PIXEL_STD 0.6`, `FC_RMAX 0.6`).
- Measured tracking noise (reprojection of each feature's ground-truth point): 0.3–0.45 px per coordinate for ordinary
  features, with a heavy tail, while snace6e1 assumed 1.5 px for all.
- Each feature now gets σ = max(0.6 px, its own triangulation residual). The chi-square gate uses that same σ;
  previously it used the fixed 1.5 px before the residual weighting.
- 0.6 px is the largest per-scene inlier noise measured (forest 0.55 px), so it is honest in every scene.

## Server result (stage 3, 24 hidden episodes, submitted 2026-11-28)

| build | mean ATE | median ATE | sim3 ATE (mean) | peak fuel/frame | mean fuel/frame |
|---|---|---|---|---|---|
| gslv_s3_snace6e1 (team) | 0.444 m | 0.411 m | | 4.03 M | |
| **snace_vsc** | **0.391 m** | **0.337 m** | 0.206 m | **3.83 M** | 2.38 M |

Mean ATE −12 %, median −18 %, peak fuel −5 %. All 24 episodes completed, with no failures and no filled frames.
The local estimate was −16 % mean ATE on 24 validation flights.

## Measured (local, `SentientNapkin/viobench-stage3` validation flights)

24 stage-3 validation flights (12 room, 6 warehouse, 6 forest; 18 mid-flight starts), full flights, vs snace6e1,
paired 95 % bootstrap:

| build | mean ATE | Δ | better on | room / warehouse / forest | peak fuel |
|---|---|---|---|---|---|
| snace6e1 | 0.484 m | | | 0.330 / 0.638 / 0.637 | 3.86 M |
| snace_vsc | 0.407 m | −16 % [−0.150, −0.007] | 16/24 | 0.253 / 0.528 / 0.595 | 3.93 M |

Restarts every 2.5 s along those flights, at offsets not used for any setting (480 starts):

| build | failed (> 1 m at 5 s) | worst at 5 s | median error at 5 s |
|---|---|---|---|
| snace6e1 | 9.0 % | 4.71 m | 0.27 m |
| snace_vsc | 3.8 % | 2.59 m | 0.19 m |

Public episodes (10, from 5 s in): mean ATE 0.887 → 0.810 m; the worst episode 1.96 → 2.46 m; peak fuel 3.81 → 3.77 M.

## Caveats

- 24 flights is a small sample. The full-flight gain is significant but its interval is wide, and the settings were
  measured on the same flights or on restarts within them. The fresh-offset restarts are a partial check, not
  independent data.
- The 24 flights come from the team's simulated stage-3 dataset, not the hidden server episodes. snace6e1's own
  stage-3 development used pools and statistics from the team's probe submission (`eecs116_vio/probe/`). Nothing
  here used them: the 24 flights are a seeded draw from the validation split with no overlap with the probe-matched
  "twin" flight sets.
- The vanishing point rarely fires in the forest (clutter), so forest starts gain little from change 1.

Development record: `JOURNAL.md` (this folder) ("Mid-flight start failures", "In-flight levers after the start",
"Remaining non-learned levers").
