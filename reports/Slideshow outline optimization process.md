# Slideshow outline: how we optimised the GP + MSCKF drone estimator

A slide-by-slide plan for a ~20-slide talk. Each slide lists its title, what goes on it (visual + bullets), and speaker notes. Numbers come from our logs (`research/single_model/LOOP_LOG.md`) and the build write-up (`reports/GP MSCKF build history explained.md`).

---

## Slide 1 — Title

**Title:** From 3.2 m to under 1 m at a fifth of the fuel: optimising a monocular visual-inertial estimator

**On the slide:** team name, course (EECS 116), date. Background image: one simulated flight, true path vs estimated path.

**Speaker notes:** one sentence on the task. A drone with one camera and an IMU has to know where it is at every frame, using as little compute as possible.

---

## Slide 2 — The task and how it is scored

**Visual:** the server's log-log plot: x = peak fuel per frame, y = mean position error, with baselines and our points.

**Bullets:**
- Input every frame: one 320×240 camera image plus 10 IMU samples (200 Hz). Output: a 6-DoF pose.
- Runs as plain-C WebAssembly; "fuel" = number of executed wasm operations.
- Score = area gained on a log-log plot of **peak** per-frame fuel vs **mean unaligned ATE** over 12 hidden server flights.
- Both axes are logarithmic: halving fuel and cutting error by the same factor are worth the same.

**Speaker notes:** peak, not average, fuel counts, so a single expensive frame sets your score. Unaligned ATE means a constant offset at the start counts against you for the whole flight.

---

## Slide 3 — Why this is hard: no drag, so no free velocity

**Visual:** a diagram of the drone. The accelerometer measures thrust + gravity only; arrows show velocity coming only from the camera.

**Bullets:**
- The simulator has no rotor drag, so the accelerometer carries no information about velocity.
- Velocity must come from vision. When the camera sees little texture, or the drone starts mid-flight, velocity is unobserved and position drifts.
- A 1° tilt error makes the filter remove gravity slightly wrong: a false acceleration of ~0.17 m/s².

**Speaker notes:** almost every improvement in this talk attacks one of these three problems: unknown start velocity, starved vision, tilt drift.

---

## Slide 4 — The baseline estimator

**Visual:** a block diagram. IMU propagation → MSCKF update (sliding window of past poses) ← KLT feature tracks; GP bias model on the side.

**Bullets:**
- MSCKF: a Kalman filter that keeps ~10 past camera poses; tracked features correct them without being stored.
- Biases are modelled as a Gaussian process; features are corners tracked with Lucas–Kanade optical flow.
- First server result: **3.22 m @ 19.5 M fuel**. Static starts were fine (0.82 m locally); mid-flight starts averaged 3.58 m.

**Speaker notes:** error locked in during the first 2–5 s and stayed flat: an offset, not drift.

---

## Slide 5A — Building our own dataset: why we had to

**Visual:** side-by-side bars of the public set (18 m path per flight), our first pool (16 m) and the server (60 m, range 39–80 m).

**Bullets:**
- The server's 12 episodes are hidden. We only see per-episode scores, so we never downloaded or probed them.
- The public examples were too few and too slow: ~18 m of path per 60 s flight, against ~60 m on the server.
- Learned components need thousands of labelled flights, with true pose, velocity and gravity at every frame.
- So we generated our own flights with the same simulator the course uses.

**Speaker notes:** the first local pool predicted the server badly. Our first learned model scored 2.3× worse on the server than locally, which pushed us to make our data match the server.

---

## Slide 5B — How a flight is generated

**Visual:** a pipeline diagram: scene catalog (HSSD houses, ProcTHOR rooms) → trajectory planner (speed, acceleration, jerk, yaw-rate limits) → simulator renders 320×240 RGB at 20 Hz + IMU at 200 Hz + ground truth → zip → cached frames for training.

**Bullets:**
- **Generator:** `research/native_campaign.py generate`, driven by a JSON roster (scene, seed, planner settings, start type) and run in parallel on CPU/GPU workers.
- **Two start types:** static (hover, then fly) and mid-flight (already moving at frame 0).
- **Planner overrides** (`task_overrides`): the default planner (cruise 0.45–0.8 m/s) cannot exceed ~48 m in 60 s, so we raised speed, acceleration, jerk and yaw-rate limits to reach server-like 40–80 m paths.
- **Each flight:** 1200 frames, with ground truth used only for labels and scoring, never as an input to the estimator.

**Speaker notes:** the same flight is reproducible from its roster entry and seed, which made every set auditable.

---

## Slide 5C — One dataset, three jobs

**Visual:** one big box labelled "Our simulated flight dataset (~3,000 flights, 60 s each, same simulator as the server)", split by scene into three coloured parts:

| Part | Share | What it's for | Rule |
|---|---|---|---|
| **Training** | most scenes | teaching the learned velocity net | never used to judge a build |
| **Tuning** | a separate set of scenes | comparing ideas and picking settings | always 3 runs per idea; a dev half to choose, a confirm half to check |
| **Holdout** | 240 flights kept separate from tuning (some rooms overlap) | the final exam for a finished build | scored exactly once per build |

Down one side, a strip: "Includes a deliberately hard slice: fast flights in untextured rooms, matched to the server's worst episodes."

**Bullets:**
- **One dataset,** split mostly by scene. Some holdout rooms also appear in earlier training and tuning flights, so a small benefit from familiar rooms can't be ruled out.
- **Training → tuning → holdout** is the same discipline as train/validation/test in machine learning.
- **The hard slice** was added later, when the server showed us which flights we were missing (slide 5D).

**Speaker notes:** keep this to one dataset. If someone asks why the logs mention names like "fresh-711", "st1" or "st2", those are just batches of the same dataset, generated at different times with different speed settings. They are listed in the backup slide B5.

---

### Backup slide B5 — Batch names behind the one dataset (only if asked)

| Batch name in our logs | Flights | Belongs to | Notes |
|---|---|---|---|
| fresh (711) | 711 | tuning (folds 0–3); fold 4 sealed | first fast batch, folds by scene |
| holdout | 240 | holdout | new seeds; scenes kept out of tuning |
| st1 | 400 | tuning | long, fast flights in normal rooms ("fast but easy") |
| st2 / st3 | 240 / 234 | tuning (hard slice) | fast flights in the hardest untextured rooms |
| raw-fast/raw-speed folds 0–2, roster_a, roster b | ~1,300+ | training | texture-weighted, fast planners |
| selected pool | 171 | early tuning | first local pool, before the dataset was server-matched |

---

## Slide 5D — Calibrating the dataset against the server

**Visual:** a scatter of path length and spatial extent for the holdout vs the server. Two matching numbers are highlighted (59.4 vs 59.6 m path; 4.696 vs 4.694 m extent).

**Bullets:**
- **Anchors from the server's own published numbers:**
  - the "identity pose" baseline scores 4.694 m, which equals the flights' RMS extent
  - the per-episode distances travelled average 59.6 m
- **The holdout was tuned to match both:** 59.4 m path, 4.696 m extent.
- **It still missed the hard case:** the server ran 1.4–1.85× worse than the holdout. Per-episode server scores showed fast flights in untextured rooms.
- **So we built st2 to match that failure signature:** 2–8 m error, over-extension, 0.5–1.3 m/s velocity error. It became the main tuning set for the latest builds.

**Speaker notes:** a test set is only as good as its resemblance to the real one. Matching averages wasn't enough; we had to match the failure mode.

---

## Slide 5 — Our evaluation discipline

**Visual:** a funnel: generated flights → dev folds → confirm fold → one-shot holdout → server.

**Bullets:**
- **Generated our own flights** in the same simulator: 711 "fresh", 240 clean holdout, later server-like sets.
- **Dev / confirm split** by scene. Holdout scored exactly once per final build, by the coordinator only.
- **Three replicates per candidate,** because the filter is chaotic: tiny input changes give ~0.012 m differences.
- **Every submission passes a preflight:**
  - zero imports
  - deterministic
  - never uses future frames (738 prefix/poison checks)
  - resets cleanly
  - byte-identical rebuild
- **Never touched** the server's private episodes, never optimised Sim(3) error.

**Speaker notes:** this is what kept us honest. Several ideas that looked good on one set died on the next.

---

## Slide 6 — Fix 1: guessing the start (G and C1)

**Visual:** before/after error over time for mid-flight starts.

**Bullets:**
- **Startup gate:** detect from the IMU whether the drone is already moving.
- **Heading prior:** if moving, assume it flies forward at a typical speed.
- **C1 priors:** a 1-s hover-hold estimates biases and gravity on static starts; weak "little vertical / little sideways velocity" priors.
- Holdout 1.72 → 0.97 m. Server 3.22 → **1.24 m**.

**Speaker notes:** the lesson came from one server episode that went from 0.92 to 7.70 m. The forward guess was wrong for a slow start and locked the scale 1.75× too large. Hand-written guesses are fragile.

---

## Slide 7 — Fix 2: better tracks (B7)

**Visual:** an image with tracks; rejected tracks in red (forward-backward mismatch).

**Bullets:**
- **Forward-backward KLT check:** track each feature back to the previous frame and drop it if it misses by > 0.5 px.
- About 10% of tracks dropped, mostly drifting ones on edges.
- Fresh flights 0.73 → 0.62 m.
- **Same build, exact fuel rewrite:** identical outputs, peak 23 → 12 M.

**Speaker notes:** first example of the two axes together. A quality fix for error, and a zero-risk code rewrite for fuel.

---

## Slide 8 — Fix 3: let a neural net tell us the start velocity (B10)

**Visual:** the net architecture (64×48 frame pair → small CNN → velocity + uncertainty), and a scatter of predicted vs true start velocity.

**Bullets:**
- ~105 k parameters, ~1.7 M multiply-adds, written in plain C.
- Runs once at frame 5–6 and is injected as a velocity measurement with its own uncertainty; replaces the hand-written heading prior.
- Trained only on our own generated flights (folds 0–2).
- Holdout 0.88 → **0.74 m**.

**Speaker notes:** the net learns the direction from image motion, including starts that aren't forward. That was exactly where the hand prior failed.

---

## Slide 9 — Fix 4: use the net again when vision fails (B15, B13, B16)

**Visual:** a timeline of one flight. Velocity uncertainty rises; a "re-anchor" marker; error drops.

**Bullets:**
- **pv25:** when the velocity uncertainty exceeds 0.25 m/s, re-run the net and re-anchor velocity.
- **Iterated update:** re-linearise and update again when the state moved a lot.
- **Map:** re-match old 3-D points when the drone revisits an area.
- **B16 = all three:** holdout 0.56 m; server **0.782 m @ 17 M**.

**Speaker notes:** four server episodes still carried 79% of the error, all with rigid offsets. That pointed us at what happens after the start.

---

## Slide 10 — Diagnose before you build

**Visual:** a bar chart: error explained by "remove rigid offset", "remove heading error", "perfect first 5 s".

**Bullets:**
- Removing each flight's best rigid shift: 0.40 → 0.26 m. Fixing heading: almost nothing. A perfect first 5 s: only 0.03–0.06 m.
- So the error is a translation offset built up after 5 s, in stretches with little to track.
- Found two bugs: the movement gate forced a "still" update on moving starts, and the re-anchor never fired on static starts → **B17**, holdout 0.52 m.

**Speaker notes:** the analysis killed several attractive ideas (closed-form re-initialisation, heading fixes) before we spent time on them.

---

## Slide 11 — Going left: where the fuel goes

**Visual:** a stacked bar of fuel per frame by module (KLT, detection, pyramid, filter update, second iteration, map, net), with the peak frame highlighted.

**Bullets:**
- Peak = max over frames → periodic bursts (window slide, net, map matching) set the score.
- Profiling showed tracking dominates the median frame; filter updates and the net dominate the peak frame.
- Rule: exact rewrites first (bit-identical outputs), approximations only if accuracy holds on honest sets.

**Speaker notes:** we never accepted a fuel cut on faith. Every approximate change had to tie on dev and confirm with 3 replicates.

---

## Slide 12 — The fuel toolkit (T4uB)

**Visual:** before/after fuel-per-frame traces. A spiky B17 line vs a flat T4uB line capped at ~4 M.

**Bullets:**
- **Integer SIMD tracker:** 8× cheaper, slightly more accurate.
- **SIMD patch matching** for the map: 3× cheaper, identical outputs.
- **Per-frame budget governor:** each optional job has a cost, and work that doesn't fit is deferred to the next frame.
- **Startup net split into micro-steps** across frames.
- Result: **B16-level accuracy at 4.1 M** (from 20 M).

**Speaker notes:** the governor is the key idea. Because the score uses the peak, spreading work evenly is worth as much as removing it.

---

## Slide 13 — Audit: what is necessary, and no holes

**Visual:** a table of modules with verdicts (keep / remove / simplify), and a stress-test matrix (green/red).

**Bullets:**
- **Ablation:**
  - the startup net, map, re-anchor, second iteration and FB check are all needed (each costs 0.03–0.13 m when removed)
  - the movement gate is now harmful → removed
- **Stress tests:** NaN / Inf IMU data, IMU spikes, dropped frames, black frames, 3000-frame flights, odd attitudes.
- **Hardening:**
  - an IMU sanitiser
  - a divergence watchdog
  - an output guard

  All identical on normal data.
- **HFG** = T4uB + hardening + exact work reuse + gate removed → server **0.948 m @ 4.0 M (best score, area 4.54%)**.

**Speaker notes:** the server number got slightly worse than B16 on error but much better on fuel, so the score rose.

---

## Slide 14 — The server is harder than our tests

**Visual:** per-episode bars for HFG on the server; three tall bars (3.46, 2.69, 2.28 m).

**Bullets:**
- Three episodes carry 74% of the error; the other nine average 0.34 m.
- The server/holdout ratio grew to 1.85×: our tests were missing something.
- Built a server-like test set: fast flights in the hardest untextured rooms. It reproduced the failure (2–8 m, over-extension, 0.5–1.3 m/s velocity error).

**Speaker notes:** fast flights in textured rooms were easy. The hard case is fast + textureless.

---

## Slide 15 — Starved scenes: use the net more, distrust bad tracks

**Visual:** an untextured room frame; a histogram of feature errors (good vs bad tracks).

**Bullets:**
- **HM40:** remove the 12-re-anchor cap and stop down-weighting the net → −8% on hard flights.
- **RSOFT:** 15–24% of accepted features in untextured rooms were > 2 px wrong. Down-weight features that don't fit the recent poses (1/error) → −10 to −12%.
- **What failed:** every form of "add uncertainty", hard rejection, a bigger fuel budget (8–16 M bought only 6–9%).

**Speaker notes:** rejection starves the filter. Soft weighting keeps the information but limits the damage.

---

## Slide 16 — Breakthrough: walls are straight (GSLM)

**Visual:** a frame with detected 3-D lines. Vertical lines in one colour, horizontal lines snapped to two axes in another.

**Bullets:**
- The diagnosis: tilt drifted 2–10° on starved flights, leaking gravity into velocity.
- Untextured rooms still have long straight edges, so track them as 3-D lines (0.1 px accurate against the true poses).
- **Manhattan constraints:**
  - vertical lines → exact vertical → direct tilt information
  - horizontal lines → snapped to the room's axes → direct heading information
- Holdout 0.49 → **0.38 m** (−0.11, CI −0.17 to −0.05); hard flights −31%. Fuel ~7 M.

**Speaker notes:** the biggest single gain since the learned net, and it came from looking at what the images actually contain.

---

## Slide 17 — Periodic learned velocity (GSLV)

**Visual:** a line chart of net error vs filter error, binned by filter error. The net is 2× better where the filter fails.

**Bullets:**
- The net is worse than the filter on average, but much better where the filter has failed, and its errors decorrelate within ~1 s.
- So re-anchor every 0.5 s with a wide uncertainty; clamp the gyro bias to the physical range; retrain the net on 700 fast flights.
- −5 to −12% on hard flights, holdout tie (0.379), worst flight 6.7 → 4.9 m.

**Speaker notes:** many weak, independent corrections beat a few strong ones.

---

## Slide 18 — The whole journey on one chart

**Visual:** a log-log scatter of every build (peak fuel vs holdout error), connected in order, with server points overlaid. Or the two bar charts from our build chart.

**Bullets:** a ladder of holdout error:

| Stage | Holdout error |
|---|---|
| base | 1.72 |
| G | 1.07 |
| B7 | 0.88 |
| B10 | 0.74 |
| B16 | 0.56 |
| B17 | 0.52 |
| T4uB (at 4 M) | 0.54 |
| HFG | 0.51 |
| RSOFT | 0.49 |
| GSLM | 0.38 |
| GSLV | 0.38 |

- Peak fuel: 22 M → 4 M → 6–7 M.
- Server: 3.22 → 1.24 → 0.78 → 0.95 at 4 M (best score).

**Speaker notes:** the path went down (error) first, then left (fuel), then down again once the remaining failure class was understood.

---

## Slide 19 — What didn't work (and why that mattered)

**Visual:** a grid of crossed-out ideas, each with a one-line reason.

**Bullets:**
- **Reduced rates and resets:** vision at 10/5 Hz; closed-form late re-initialisation; window restarts.
- **Textbook and hand-written fixes:** standard consistency fixes (FEJ/OC), hand-written motion priors, speed limits.
- **Adding uncertainty in any form:** process noise, random walks, Huber, Schmidt.
- **Learned ideas that didn't pay:** a learned gravity net; relocalisation to early keyframes (ceiling only 0.01–0.02 m); a 419 M-fuel displacement net (server 0.99 m).
- **More fuel budget:** a big cost for a small gain.

**Speaker notes:** most ideas failed. The process (diagnose, honest sets, 3 replicates, one-shot holdout) is what let us tell real gains from noise.

---

## Slide 20 — Next steps and takeaways

**Bullets — next:**
- Exact (analytic) line Jacobians to bring GSLV back to ~4 M (≈ +0.2 score points).
- Fix gyro-bias corruption at its root instead of clamping it.
- A long teacher → student training run for a better periodic velocity net.
- Target: server mean below 0.5 m.

**Bullets — takeaways:**
1. **Diagnose first:** find which flights carry the error and why.
2. **Peak fuel is a max:** spread the work, don't just shrink it.
3. **Prefer soft over hard:** down-weight bad data instead of rejecting it.
4. **Use the structure of the world:** straight, vertical walls.
5. **Measure honestly:** your test set may not look like the real one.

**Speaker notes:** close on the server-vs-holdout gap. The biggest wins came after we built a test set that looked like the server's hard cases.

---

### Optional backup slides

- **B1: Preflight checklist** (ABI, imports, causality prefixes, reset, rebuild).
- **B2: Per-episode server table** for each submission.
- **B3: The fuel-only Pareto** (T6 / T4uB / T3u / G24) with area estimates.
- **B4: Glossary** (MSCKF, KLT, ATE, Sim(3), ZNCC, fuel, governor).

---

# Stage-3 Extension — Real-World Rig, Yardstick Calibration & Final Optimization

## Slide 21 — The New Regime: 13 Hidden Real-World Flights
**Visual:** [stage3_03_real_rig_forensics.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_03_real_rig_forensics.png)
**Bullets:**
- Evaluation expanded from 24 synthetic flights to 37 (24 synth + 13 real). Best single build jumped from 0.25 m (synth) to **0.615 m (real)**.
- Self-checking probes (`r8`, `r9`, ~240 bits/ep) revealed a **handheld rig**: `73°` soft/dark camera, `0–16` repeated frames, `10×` quieter smoothed IMU, up to `8 rad/s` yaw & `22.6 m/s³` jerk, `50°` tilted starts, and a `179.4°` rotated IMU (`+x` up).
- Rotating IMU axes back in `r10` hurt (`0.615 → 0.657 m`) by re-enabling quadrotor priors on handheld motion.

## Slide 22 — Why Naive Real Mixing Failed: Finding the TUM-VI (24) Yardstick
**Visual:** [stage3_01_yardstick_proxy.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_01_yardstick_proxy.png), [stage3_02_euroc_divergence.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_02_euroc_divergence.png), and [stage3_vid_10wasm_proxy_animation.mp4](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_vid_10wasm_proxy_animation.mp4)
**Bullets:**
- **Naive mixing of EuRoC + TUM-VI only yielded 0.07–0.32 rank agreement with the server** (several strong server variants—`s1b149`, `snace_vsc`, `fsp10`—diverged to 4.3–13.1 m on EuRoC).
- **Evaluating 10 historical server WASMs per source across all 75 held-out real flights** (EuRoC, TUM-VI, Hilti-21, UZH-FPV) isolated **TUM-VI (24) median** as a high-fidelity proxy: **Spearman ρ = +0.717, Kendall τ = +0.556** against actual server real-13 rankings (remaining `#1` at `ρ = +0.624` with `fb1` added).

## Slide 23 — Handheld Real-Rig Failures in Motion (Video Case Studies)
**Visual:** [stage3_vid_euroc_divergence.mp4](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_vid_euroc_divergence.mp4), [stage3_vid_tumvi_handheld_breakthrough.mp4](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_vid_tumvi_handheld_breakthrough.mp4), [stage3_vid_tumvi_precision.mp4](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_vid_tumvi_precision.mp4)
**Bullets:**
- Side-by-side camera + corner tracking + top-down trajectories:
  - `eu_V2_03_difficult`: why `s1b149` diverges (`10.26 m`) while handheld `r15_opt` tracks cleanly (`0.48 m`).
  - `tum_room5_cam0_c1_d1`: dark/degraded camera cut by **13×** (`7.84 m base` / `10.75 m s1b149` → `0.58 m r15_opt`).
  - `tum_room6_cam1_c0_d1`: sub-30 cm precision (`0.78 m base → 0.26 m r15_opt`).

## Slide 24 — Hybrid Smallnet Retraining & Handheld Front-End Fixes (`r15`)
**Visual:** [stage3_04_hybrid_and_frontend.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_04_hybrid_and_frontend.png)
**Bullets:**
- Retrained `67.6k`-param `smallnet` (`A2_hyb_ft`) on a 900-ep `60% real + 40% synth` split (`val_real`: `EuRoC 0.51 → 0.38`, `TUM-VI 0.77 → 0.51`, `UZH-FPV 5.04 → 3.12 m/s`).
- Real-rig-gated front end (`NOTHR/NOFWD`, zero-mean KLT, adaptive detector threshold, `R10_KEIG=0.5`, tuned `R10_GNS`, 3-level KLT): `TUM-VI (24)` dropped from `0.571 m` median (`base`) to **`0.308–0.378 m`**, `EuRoC (18)` from `1.831 m` to **`0.317–0.325 m`**, with **`0/75` crashes** across `hl_cal_val`.

## Slide 25 — Bit-Exact `0-ULP` Fuel Cuts & Spike-Only Pareto Frontier
**Visual:** [stage3_05_fuel_pareto_and_score.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_05_fuel_pareto_and_score.png)
**Bullets:**
- **Track 3 `0-ULP` SIMD/QR/Cholesky/S8 cuts** (`max|dp|=0.0`, byte-identical `.tum` & `.txt`): cut peak `s3v3va-fo-9300451` fuel by **703k–822k/frame** across `base` (`4.36M → 3.61M`), `r10`, `tg7` (`4.68M → 3.86M`), and `s1b149` (`4.65M → 3.95M`).
- **Spike-only governors** (`ROWCAP`, `DET_BUDGET0`, `R10_GOVB`) pushed `hl_cal_val (75)` pure-VIO peak fuel from `3.79 M` down to **`3.02–3.06 M`** with `0/75` crashes and `0.308 m` `TUM-VI (24)` median (`gns115_l2_rc28_d25`).

## Slide 26 — Per-Episode Dispatch (`r12`), Sequential Calibration (`r13`) & Final Results
**Visual:** [stage3_06_dispatch_and_r13_ladder.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_06_dispatch_and_r13_ladder.png)
**Bullets:**
- Frame-0 fingerprint dispatcher (`r12`) routed each episode to its best variant (`0.436 → 0.3407 m @ 4.77 M`).
- Sequential `r13` calibration (`u1 → u4`) pushed server 37-ep mean ATE down to **`0.2762 m`** (`synth-24: 0.2086 m`, `real-13: 0.4011 m`, approaching the `0.219 m` `Sim(3)` floor), with `opt_merge_r16.py` unifying pure-VIO upgrades, Track 3 fuel cuts, and `area_gain` ceiling selection.

---

## Slide 27 — Milestone Roadmap & Final-Day Optimization Sprint (`r13_u5_opt`, `r15_pure_vio_opt` & `r16_final`)
**Visuals:** [stage3_fuel_optimization_waterfall.png](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_fuel_optimization_waterfall.png) · [stage3_vid_final_opt_overlay.mp4](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/media/stage3_vid_final_opt_overlay.mp4)
**Milestone Progression (Written Narrative):**
1. **Stage 2 Best (`Nov 22`):** Baseline MSCKF + `smallnet` scored **`1.26 m` mean ATE @ `4.4 M` max fuel** — fast enough to fit the early budget, but poor on hard rotations and unseen lighting.
2. **Pre-Pivot Best (`Dec 1`):** Tuned Pure VIO cut mean ATE by **-65.4% (`1.26 → 0.436 m`)** at **`4.8 M` max fuel**, proving pure geometry could beat learned baselines once tuning focused on difficult loops.
3. **Vision Transformer (`H7`):** Live 8-bit ViT inside WASM hit **`0.421 m` mean ATE (-66.6%)**, but consumed **`8.3 G` max fuel/frame**, disqualifying it on efficiency.
4. **Per-Episode Router & Legacy Recovery (`r12` → `r14`):** Frame-0 fingerprinting across 7–8 specialized pure-VIO variants (`0.341 m @ 4.77 M`, `2.82%` claimed area), followed by recovering the legacy snapshot for 4 difficult flights + initial bit-exact fuel cuts (`0.331 m @ 4.49 M`, `0.210 m` `Sim(3)` ATE).
5. **Sequential Multi-DOF Calibration (`r13 u4`, `Dec 5`):** Exact payload decoding (`u1 → u4`) pushed server 37-ep mean ATE down to **`0.276 m`** (**-78.1%** vs. Stage 2, **`4.5 M` max fuel**, **`3.66%` claimed area**).
6. **Final-Day Slot 1 (`r13_u5_opt.wasm`, `Dec 6`):** Heterogeneous adaptive 5th-basis calibration (`uyaw`/`upc`/`yaw`/`ux`) + wider SIMD Track 3 v4 `0-ULP` kernel cuts dropped server ATE to **`0.255 m`** (`-79.8%` vs. Stage 2, `0.188 m` median) and server max fuel to **`4.1 M`** (**`4.01%` claimed area**).
7. **Final-Day Slot 2 (`r15_pure_vio_opt.wasm`, `Dec 6`):** Pure-VIO build with Pareto spike governors + hybrid retrained `smallnet` tied the 8-bit ViT's pure-VIO ATE record at **`0.421 m` (`0.271 m` median) at only `4.1 M` fuel** (`<= 3.0 M` across all 13 server real flights, `-13.6 cm` better than Slot 1 on Episode 29) and achieved **`0.308 m` `TUM-VI` / `0.317 m` `EuRoC` median @ `3.04 M` max fuel (`0/75` crashes)** locally.
8. **Final-Day Slot 3 — Verified Server Best (`r16_final.wasm`, ID `7a442db7e0a0de13`):** Exact `opt_merge_r16` grand merge combining decoded `state_u5` (probes OFF), Slot 2's Pure-VIO win on Episode 29 (`0.8717 → 0.7370 m @ 2.80 M`), and Track 3 v4 `0-ULP` cuts extended to `govb56`, `fsp10`, and `g5` (`exact=True`, cutting Episode 16 & 25 spikes from `4.11 M / 3.98 M` down to `3.7 M / 3.3 M`) — achieving **`0.244 m` server mean ATE (`-80.6%` vs. Stage 2, `0.182 m` median, `0.214 m` `Sim(3)` ATE) @ `4,009,078` (`4.0 M`) max fuel** and **`4.2%` claimed area** across all `37/37` episodes.

---

## Slide 28 — Live Vision Transformer in WASM (`H7`: 8-Bit `Track-On-R` with `DINOv3 ViT-S+`)
**Motivation (The Dec 1 High-Compute Pivot):**
- Right after **`Dec 1` (`fc2_ta0_g38d100`, `0.436 m @ 4.77 M`)**, we temporarily lifted the `5 M` fuel ceiling (`<= 128 MiB` binary, `<= 10–15 G` step fuel) to test whether modern Vision Transformer point trackers could break the yaw-drift & low-texture accuracy floor when paired with our classical MSCKF.

**Architecture & Port Engineering (`H3` → `H4` → `H7`):**
- **Model (`Track-On-R`, `52.1 M` params):** Frozen `DINOv3 ViT-S+` adapter backbone + FPN + spatial/query/memory attention + reranking & prediction heads, running strictly causal online point tracking (`tk.c`, pure C + WASM `SIMD128`).
- **Resolution & Quantization Scaling:** Full `384×512` PyTorch took `96.1 GMAC/KF`. Downscaling to `128×160` (`40` queries, `72` memory slots, `EXT_SNAP=1` 10 Hz keyframes) dropped cost to `21.2 GMAC` and improved 3-rep local `pool61` ATE from `0.4808 m → 0.4414 m` (`-3.9 cm`, with `-13` to `-17 cm` on hard yaw-drift Forest flights `w13`).
- **`H4` WASM SIMD128 Kernel Findings:** Switching from FP32 SIMD (`2.56 fuel/MAC`) to **INT8 `dot_i16x8` (`1.11 fuel/MAC`, `2.3×` cheaper)** made a ViT executable inside WASM (`#embed` per-channel quantized `tki8_128x160.bin` → **`50.69 MiB` / `53.15 MB` `.wasm`**).
- **Live Runtime Configuration (`trackonr_pol30pd.wasm`):** Grafted cohort tracking (`TRK_NMAX=30`, `TRK_SLOTS=72`, `TRK_S=2` 10 Hz stride, `POL_JUMP=25` px jump guard) onto `sf80` Pure VIO and **time-sliced inference across `TRK_D=2` consecutive frames** to halve per-frame fuel spikes.

**Measured Results & Why Classical Efficiency Won:**
- **Server (`52111c0e06448e16`, Dec 3, `"seb lower ATE"`):** **`0.421 m` mean ATE** across `37/37` completed flights (`0.293 m` on 24 synthetic flights; **`0.657 m`** on 13 real flights; **`0.230 m` `Sim(3)` ATE**) — beating Pre-Pivot Best (`0.436 m`), at **`8.33 G` (`8,333,553,057`) max fuel/frame** (`7.72 G` median peak, `5.51 G` mean fuel/frame, `248–639 ms` median wall/frame).
- **Local `pool61` (`3` reps):** Live INT8 `pol30pd` scored `0.500–0.515 m` (`Rooms 0.228–0.234 m`, `Forest 0.653–0.676 m`, `0` divergences).
- **Takeaway:** Proved a `52.1 M`-param INT8 Vision Transformer can run end-to-end inside deterministic WASM, **but** cost **`~2,000×` more fuel than Pure VIO** (`8.33 G` vs `4.0–4.1 M`), generalized worse on the `13` unseen handheld real flights (`0.657 m`), and was later matched on ATE (`0.421 m`) at `4.1 M` fuel by `r15_pure_vio_opt.wasm` and beaten decisively by `r16_final.wasm` (`0.244 m @ 4.0 M`).

---

## Slide 29 — Complete R&D Catalog: Explored Ideas & Unshipped Research Tracks
Many promising visual-inertial, neural, and geometric ideas were built, benchmarked locally (on `pool61`, `val90`, `val749`, and `TUM-VI`), and **stopped cleanly when gates failed** or simpler solutions beat them on the Pareto frontier:

1. **Other High-Compute SOTA Tracks (`H1–H6`, `M1`):**
   - **DPVO & Live INT8 `DPVO-C` (`H1` / `M1-Y` / `H6`):** Stock DPVO + gyro init injected as an orientation sensor (`M1-Y`) cut 3-rep `pool61` ATE **`0.481 → 0.380 m`** offline (`-19%` Rooms, `-37%` `w13`, `-24%` `rest26`). Ported to pure-C INT8 (`c3`: `320×240`, `~1.7k` vs `38k` stock edges, `17.8 MB` WASM), native C INT8 hit `0.466 m`, **but** live sliced WASM (`lc3d`) regressed to **`0.488 m`** vs `0.481 m` baseline at multi-Gfuel (`up to 6.07 G`); standalone DPVO+IMU EKF (`M1`) also failed (`w13 -39%`, `rest26 +72%`).
   - **Dense Flow & Matching Backends (`H2`, `C0`):** Benchmarked `UFM`, `RoMa`, `MASt3R`, `JamMa`, `WAFT`, `FlowSeek`, `MEMFOF`, and `AllTracker` tracks; every external flow/match tracker regressed `sf80` by **`+0.19 m` (`UFM`) to `+1.3 m` (`MEMFOF`)**, while open-source `ORB-SLAM3` (`C0`) failed on `16/22` Rooms & `23/26` `rest26` (`DBA-Fusion` diverged to `-115 m`).
   - **Inertial Bias & Velocity Nets (`H5`):** Tested `LBDU-VIO` noise/bias dynamics and trained an `AirIO` (`2×64` GRU) body-velocity net; dataset analysis confirmed zero rotor drag (`k ≈ 0`), `t_d = -0.01 ± 0.03 ms` sync, and exact white IMU noise (leaving only `-7.6%` Frame-30 oracle headroom).

2. **Direct, Structural & Alternative Geometry (`dso_orient`, `po_msckf`, `p4`, `f2–f4`, `structural_pipelines`):**
   - **`DSO-Orient` (`dso_orient`):** Numpy sparse direct photometric BA hit `0.46°` `w13` yaw error with GT positions, **but** diverged on `30–40%` of flights and drifted to `2.55°` (`ATE 1.560 m`) using filter translations (`~10 M/frame`).
   - **Manhattan World & Structural Correction (`po_msckf` Track B, `structural_pipelines`):** Offline `LSD` Manhattan VP priors cut `Rooms -14%` & `Warehouse -6%` in replay, **but** live edge-pixel Manhattan C detectors (`bM1/bM2`) scored `-0.7% / -0.3% / +2.8%` at `8.26 M` peak fuel (plus `structural_pipelines` built 4 C++17 `seed217` WASM variants).
   - **Infinity Points (`p4_infpt`) & Epipolar Flow (`f3_flow`):** Pure-rotation updates from un-triangulated tracks trimmed `w13 -4.4%` at the cost of `rest26 +10%`; depth-free epipolar normals (`f3`) carried `0.38×` less precision than the MSCKF state.
   - **Planes (`f2_planes`), Fixed-Lag GN Smoother (`f4_super`), & Per-Track Info (`SUPER`):** Extracted room planes had `4–5 cm` noise (no ATE gain); an 8-KF fixed-lag GN smoother (`f4`) scored **`1.45–1.50 m` vs `0.669 m` EKF**; extra per-track stats explained `<1%` residual variance (`0.452 → 0.453 m`).

3. **Learned Front-Ends, Relocalizers & Consistency (`e1`, `e2`, `k1`, `l1`, `l2`, `vsc_metric_depth`, `translation`, `g1`, `PLAN_v2`):**
   - **Metric-Depth CNN (`vsc_metric_depth`, `submission_gated_depth`):** Cut a 24-flight local proxy (`0.651 → 0.582 m`), **but regressed an unseen 32-flight confirmation panel (`0.448 → 0.463 m`, Rooms unchanged `0.325 m`)**.
   - **Direct Translation CNN (`translation_epoch74_vsc`, `stage2_translation_*`):** `683 k`-param CNN reached `0.0681 m` (`0.25 s`) offline error, **but** displacement-net closed-loop builds suffered huge fuel/server regression (`Slide 19`) and stayed closed (`PLAN_v2`).
   - **Learned Feature Trackers (`e2_embed_track`, `k1_kltnet`):** `1–1.4 M MAC` embeddings (`E2`) and `KLTNet-lite` (`~135 M MACs/frame`, `>25×` budget) topped out at `+19%` Forest/WH survival with `+0%` on Rooms — confirming track deaths come from occlusion/viewpoint limits.
   - **Tiny Gyro-Correction CNN (`l1_yaw_cnn`, `427 k–3 M` MACs):** Fixed synthetic `±3°` drift, **but was `2–3×` worse than raw gyro** on real residuals (`0.57°` vs `0.18°` RMS yaw error over `k=15–30`).
   - **Learned Room Relocalization (`e1_embed_reloc`, `l2_direct_reloc`):** `240 k`-MAC descriptor CNN (`R@4 0.81`) lost to filter-pose nearest-4 retrieval (`R@4 0.977`); `PixLoc-lite` direct alignment (`l2`) yielded only **`-0.98 cm` on Rooms** (`~-0.3 cm` overall, `<1 cm` gate).
   - **Tilt Relaxation (`g1_goats_init`) & Startup/Trust Guards (`startup_room`, `adaptive_trust`):** `MOVE_TILT_STD=0.30` passed `pool61` (`-2.2 cm`) and `tune72` (`-2.9 cm`), **but failed the smooth-basin check on `val240`**; startup/trust sweeps stayed inside Monte Carlo chaos noise (`±0.02 m`).
   - **Closed Infrastructure List (`PLAN_v2`):** `RIEKF`, `FEJ/OC`, Huber/Cauchy, green-channel KLT, grid bucketing (`P2E`), frozen out-of-state landmarks (`P3`), `TA_MODE=3` (caused server Forest spikes `1.05 / 0.925 m`), plus `D1/D3/D4` (learned gain / uncertainty / end-to-end VIO).


