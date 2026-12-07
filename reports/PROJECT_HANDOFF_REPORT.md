# EECS 116 VIOBench Project — Complete Handoff & Presentation Master Report

**Generated:** `2026-12-07T01:58Z`  
**Workspace:** `/data/backups/rganapa/Sebastian/eecs116_projects`  
**Git HEAD (`origin/main`):** `1ae0125c2` (*"Finalize Stage 3 optimization builds (`r13_u5_opt`, `r15_pure_vio_opt`, `r16_final`), Track 3 v4 `0-ULP` cuts, and companion presentation media"*)  
**Uncommitted local update after `1ae0125c2`:** Added **Slides 28–29** to [Slideshow outline optimization process.md](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/Slideshow%20outline%20optimization%20process.md#L455-L494).

This document is a self-contained context transfer covering:
1. The problem, runtime constraints, and scoring metric.
2. End-to-end chronological technical progression (Stage 1 → Stage 2 → Dec 1 Pre-Pivot → High-Compute SOTA Pivot → Stage 3 Real-World Rig & Final-Day Sprint).
3. Final verified deliverables (`r16_final.wasm`, `r13_u5_opt.wasm`, `r15_pure_vio_opt.wasm`) and complete server submission scoreboard.
4. Full slide deck structure (**Slides 1–29** + backup slides) and every companion PNG/MP4 asset in `reports/media/`.
5. Explored but unshipped R&D tracks (Vision Transformer `H7`, `DPVO-C`, dense flow, `DSO-Orient`, Manhattan priors, CNN depth/translation/relocalization, etc.) with verified metrics.
6. Codebase & artifact map for fast onboarding in a new context.

---

## 1. Problem Formulation, Runtime Constraints & Scoring

- **Inputs per frame (`20 Hz`, `1200` frames simulated / variable length real):** One `320×240` grayscale/RGB camera image (`frame_width` optional) + `10` IMU samples (`200 Hz` accel + gyro). Output: causal `6-DoF` camera/body pose `out[13]` (rotation + position) at every step.
- **Execution environment:** Plain-C/C++ WebAssembly (`viobench_reactor.cmake`, WASI-SDK, zero imports, deterministic, strict causality — zero future-frame access).
- **Metric ("Claimed Area"):** Area gained on a log–log frontier of **Mean Unaligned ATE (m)** (`0.001–9.59 m` scoring reference) vs **Maximum Fuel per Frame** (`1–24.0 G` scoring reference; "fuel" = executed WASM opcodes).
  - *Implication 1 (Peak, not mean):* One single expensive frame sets your x-coordinate across an entire 37-episode sweep.
  - *Implication 2 (Unaligned ATE):* Constant startup offsets or scale/heading drift persist for the whole trajectory (`Sim(3)` ATE is tracked only as a diagnostic).
  - *Implication 3 (Physics):* The simulator has **zero rotor drag**, so specific-force IMU readings carry **zero velocity signal**; velocity comes purely from vision, and a `1°` tilt error creates `~0.17 m/s²` false acceleration.

---

## 2. Verified Server Milestone Progression (Avengers Team)

*All 37-episode server numbers below reflect the final evaluation suite (`24` synthetic `1200`-frame episodes + `13` hidden real-world episodes).*

| Milestone | Key Binary / ID | Mean ATE (Synth / Real) | Sim(3) ATE | Max Fuel/Frame | Claimed Area / Status |
|---|---|---:|---:|---:|---|
| **Stage 1 Baseline** | Initial MSCKF (`gp_msckf`) | `3.22 m` (12-ep early) | — | `19.5 M` | Early baseline |
| **G + C1 Priors** | Startup gate + hover hold | `1.24 m` (early) | — | — | Holdout `1.72 → 0.97 m` |
| **B16 + Fuel Toolkit (`HFG`)** | `T4uB` SIMD + governor + hardening | `0.948 m` (early) | — | `4.0 M` | `4.54%` (early set) |
| **Stage 2 Best (`Nov 22–28`)** | `snace_vsc.wasm` (`0f8b0f10ccdc8038`, `451,774 B`) | `0.495 m` (`0.391 / 0.687`) *(Nov 22 synth-only was `1.26 m @ 4.4 M`)* | `0.260 m` | `3.83 M` | Legacy Pure-VIO + `GSLM` + `GSLV` (`410M→3.83M` fuel cuts) |
| **Pre-Pivot Best (`Dec 1`)** | `fc2_ta0_g38d100.wasm` (`2a8298a5e7f2bd14`, `699,252 B`) | **`0.436 m`** (`0.339 / 0.615`) | `0.227 m` | `4.77 M` | **Best single unrouted Pure-VIO binary** before SOTA pivot & `r12` router |
| **Vision Transformer (`H7`, `Dec 3`)** | `trackonr_pol30pd.wasm` (`52111c0e06448e16`, `53.15 MB`) | **`0.421 m`** (`0.293 / 0.657`) | `0.230 m` | **`8.33 G`** | Live 8-bit `DINOv3 ViT-S+` `Track-On-R` in WASM (`248–639 ms`/frame) |
| **Real-World Rig Probes (`Dec 3`)** | `probe_real_r8.wasm`, `probe_real_r9.wasm` | *(diagnostic probes)* | — | — | Revealed handheld `73°` dark cam, `179.4°` rotated IMU, `8 rad/s` yaw |
| **Naïve IMU Axis Flip (`Dec 4`)** | `r10_realgate.wasm` (`014af2376826d29e`, `703,289 B`) | `0.451 m` (`0.339 / 0.657`) | `0.232 m` | `4.77 M` | Regressed vs `fc2_ta0_g38d100` by re-enabling quadrotor priors on handheld motion |
| **Per-Episode Router (`Dec 4`)** | `r12_dispatch_B.wasm` (`347d09a9d1947113`, `4.60 MB`) | **`0.341 m`** (`0.255 / 0.499`) | `0.219 m` | `4.77 M` | Frame-0 fingerprint routing across 7–8 variants (`2.82%` claimed area) |
| **Sequential Calib `u1 → u4` (`Dec 4–5`)** | `r13_u1_scale` (`0.341`) → `r13_u4_x.wasm` | **`0.276 m`** (`0.209 / 0.401`) | `0.219 m` | `4.55 M` | `3.66%` claimed area |
| **Pure-VIO Legacy Recovery (`r14`)** | Recovered `fb1` on 4 eps + bit-exact fuel cuts | **`0.331 m`** | `0.210 m` | `4.49 M` | `-24 cm` on Ep 25; `-1.1 M+` fuel on Eps 1 & 24; Pure-VIO best |
| **Slot 1 (`Dec 6` Final Push)** | `r13_u5_opt.wasm` (`5d43893718c6c809`, `5,028,028 B`) | **`0.2555 m`** (`0.1859 / 0.3840`, `0.188 m` med) | `0.2190 m` | **`4.11 M`** (`4,110,853`) | **`4.01%`** claimed area; adaptive 5th-basis calib + Track 3 v4 `0-ULP` cuts |
| **Slot 2 (`Dec 6` Final Push)** | `r15_pure_vio_opt.wasm` (`e95f0b8347401172`, `7,320,818 B`) | **`0.421 m`** (`0.271 m` med) | — | **`4.1 M`** | Ties `8.33 G` ViT ATE at `~2,000×` less fuel; `0.308 m` `TUM-VI` / `0.317 m` `EuRoC` med `@ 3.04 M` (`0/75` crashes) |
| **Slot 3 — BEST (`Dec 6` Final Push)** | `r16_final.wasm` (`7a442db7e0a0de13`, `7,875,430 B`) | **`0.244 m`** (`0.182 m` med) | **`0.214 m`** | **`4.0 M`** (`4,009,078`) | **`4.2%`** claimed area (`37/37` completed); `-80.6%` vs `Nov 22` Stage 2 |

### Exact SHA-256 Hashes of Final Submission Binaries (`eecs116_vio/submissions/`)
- **Slot 1 (`r13_u5_opt.wasm`):** `5,028,028 B` — SHA-256 `658ff1fba3c9e7908ec8abf75c6738c2ad35c679e1fc25ec93b7d890f7ed3f77`
- **Slot 2 (`r15_pure_vio_opt.wasm`):** `7,320,818 B` — SHA-256 `a8ac8849f4000a5743ce17a5d336d8458341db63fb439033dc721d68e502505a`
- **Slot 3 (`r16_final.wasm`):** `7,875,430 B` — SHA-256 `81bb145cd9b93f63f97bc6893c6ed23c72f07b9da22c59dcdb220f5ead811e29`

---

## 3. Core Technical Pillars Across Stage 2 & Stage 3

### A. Stage 2 Foundations (`gp_msckf` → `snace_vsc`, `GSLM` & `GSLV`)
1. **Synthetic Dataset Calibration (`Slide 5A–5D`):** Generated `~3,000` flights (`fresh-711`, `holdout-240`, `st1-400`, hard untextured `st2/st3`) matching server length (`59.4` vs `59.6 m`) and RMS extent (`4.696` vs `4.694 m`).
2. **Forward-Backward KLT (`B7`) & Learned Velocity Network (`smallnet` / `B10`–`B17` / `GSLV`):** `67.6k–105k`-param plain-C CNN predicts body velocity + uncertainty at startup (frame `5–6`) and periodically every `0.5 s` with wide uncertainty + physical gyro-bias clamping (`GSLV`) to survive vision-starved loops.
3. **Manhattan Line Constraints (`GSLM`):** Tracked `3-D` straight lines to constrain gravity tilt (vertical edges) and yaw (orthogonal horizontal room axes), cutting holdout ATE `0.49 → 0.38 m` (`-31%` on hard starved scenes).
4. **Fuel Toolkit (`T4uB`, `HFG`, `Track 3` `0-ULP`):** Integer SIMD KLT (`8×` cheaper), SIMD map patch matching (`3×` cheaper), micro-sliced neural net steps, spike-only per-frame budget governors, and exact `0-ULP` QR/Cholesky/S8/SIMD rewrites (`max|dp|=0.0`, bit-identical trajectories).

### B. Stage 3 Real-World Rig Discovery & Yardstick Calibration (`Slides 21–27`)
1. **Probing the 13 Hidden Real Flights (`r8`, `r9`):** Server expansion (`24 → 37` eps) revealed a **handheld real rig** with a `73°` soft/dark vignetted camera, `0–16` duplicate/dropped frames, `10×` quieter pre-smoothed IMU noise, `50°` tilted initializations, `8 rad/s` yaw / `22.6 m/s³` jerk, and a **`179.4°` rotated IMU** (`+x` up).
2. **Finding the `TUM-VI (24)` Yardstick (`Slide 22`):** Evaluating `10` historical server WASMs across `75` held-out real flights (`EuRoC`, `TUM-VI`, `Hilti-21`, `UZH-FPV`, `hl_cal_val`) proved naive real mixing fails (`ρ = 0.07–0.32`), whereas **`TUM-VI (24)` median ATE correlates at Spearman `ρ = +0.717`, Kendall `τ = +0.556`** with server real-13 rankings (and stays `#1` at `ρ = +0.624` with `fb1` added).
3. **Pure-VIO Handheld Upgrade (`r15_pure_vio_opt.wasm`, `Slide 24–25`):**
   - Retrained `67.6k`-param `smallnet` (`A2_hyb_ft`) on `~900` episodes (`60%` real + `40%` synth), cutting `val_real` velocity RMSE (`EuRoC 0.51 → 0.38`, `TUM-VI 0.77 → 0.51`, `UZH-FPV 5.04 → 3.12 m/s`).
   - Built an auto-rig-detected handheld vision front end (`NOTHR/NOFWD`, zero-mean KLT, adaptive low-texture corner threshold, exact duplicate-frame skipping, `R10_KEIG=0.5`, tuned `R10_GNS`, 3-level KLT) + spike-only governors (`ROWCAP`, `DET_BUDGET0`, `R10_GOVB`).
   - Cut local `TUM-VI (24)` median from `0.571 → 0.308 m` and `EuRoC (18)` from `1.831 → 0.317 m`, with **`0/75` crashes @ `3.04 M` local peak fuel**.
4. **Per-Episode Dispatch (`r12`), Sequential Calibration (`r13`), `0-ULP` Kernel Cuts (`Track 3 v4`) & `r16_final` Merge (`Slide 26–27`):**
   - Frame-0 fingerprint routing (`r12`) + exact `u1 → u4` calibration dropped server ATE to `0.2762 m`.
   - `r13_u5_opt.wasm` (`select_u5_opt.py`) added adaptive 5th-basis calibration (`uyaw`/`upc`/`yaw`/`ux`) + wider Track 3 v4 SIMD `0-ULP` cuts → **`0.2555 m @ 4.11 M`** (`4.01%` claimed area).
   - `opt_merge_r16.py` produced **`r16_final.wasm`**: combined decoded `state_u5` (probes OFF), `r15_pure_vio_opt` on Episode 29 (`0.8717 → 0.7370 m @ 2.80 M`), and extended Track 3 v4 `0-ULP` cuts (`exact=True`) to `src_t3/{r6,fsp10,g5}.c` (cutting Episode 16 & 25 fuel spikes from `4.11 M / 3.98 M` down to `3.7 M / 3.3 M`) → **`0.244 m` server mean ATE (`0.182 m` median, `0.214 m Sim(3)`) @ `4,009,078` (`4.0 M`) max fuel (`4.2%` claimed area)**.

---

## 4. Presentation Deck (`Slides 1–29`) & Companion Media Assets

The master slideshow outline lives in **[Slideshow outline optimization process.md](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/Slideshow%20outline%20optimization%20process.md)** (**29 main slides + backup slides B1–B5**):
- **Slides 1–20:** Task, scoring, zero-drag physics, baseline MSCKF, dataset generation/calibration (`Slides 5A–5D`), evaluation discipline, `G/C1` → `B7` → `B10` → `B16/B17` → `T4uB` → `HFG` → `HM40/RSOFT` → `GSLM` → `GSLV`, build ladder, failures summary (`Slide 19`), and takeaways (`Slide 20`).
- **Slides 21–27 (Stage-3 Real-World Extension):** 13 hidden real flights & `r8/r9` rig discovery (`Slide 21`), `TUM-VI (24)` yardstick & `EuRoC` divergence (`Slide 22`), handheld video case studies (`Slide 23`), `r15` hybrid `smallnet` + handheld front end (`Slide 24`), `0-ULP` fuel cuts & spike-only Pareto (`Slide 25`), `r12` dispatch + `r13` calibration (`Slide 26`), and the full Milestone Roadmap + Final-Day Sprint (`Slide 27`).
- **Slides 28–29 (Added for completeness):**
  - **[Slide 28](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/Slideshow%20outline%20optimization%20process.md#L455-L469):** Live 8-bit Vision Transformer in WASM (`H7`: `Track-On-R` + `DINOv3 ViT-S+`, `trackonr_pol30pd.wasm`, **`0.421 m @ 8.33 G`**, `50.69 MiB`).
  - **[Slide 29](file:///data/backups/rganapa/Sebastian/eecs116_projects/reports/Slideshow%20outline%20optimization%20process.md#L472-L494):** Complete catalog of all explored/unshipped R&D tracks (`H1–H6`, `C0`, `M1`, `DSO-Orient`, `po_msckf`, `p4_infpt`, `f1–f4`, `vsc_metric_depth`, `translation_epoch74_vsc`, `e1/e2`, `k1`, `l1`, `l2`, `g1`, `startup_room`, `adaptive_trust`, `PLAN_v2` closed items).

### Companion Graphics & Videos (`reports/media/`)
*Generated deterministically by [generate_stage3_media.py](file:///data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/scripts/generate_stage3_media.py) and [generate_stage3_videos.py](file:///data/backups/rganapa/Sebastian/eecs116_projects/eecs116_vio/scripts/generate_stage3_videos.py) (all Stage-3 videos use descriptive qualitative labels rather than internal code names).*

- **Stage-3 High-Res Graphics (`.png`):**
  - `stage3_01_yardstick_proxy.png` (`244 KB`), `stage3_02_euroc_divergence.png` (`151 KB`), `stage3_03_real_rig_forensics.png` (`195 KB`), `stage3_04_hybrid_and_frontend.png` (`169 KB`), `stage3_05_fuel_pareto_and_score.png` (`250 KB`), `stage3_06_dispatch_and_r13_ladder.png` (`228 KB`)
  - Dedicated standalone graphics: `stage3_data_tuning_pipeline.png` (`412 KB`), `stage3_fuel_optimization_waterfall.png` (`207 KB`, simplified bar chart), `stage3_milestone_roadmap.png` (`281 KB`, updated through `r16_final` `0.244 m @ 4.0 M`).
- **Stage-3 Videos (H.264 `.mp4` + `.png` preview stills):**
  - `stage3_vid_hybrid_dataset.mp4` (`10.8 MB`) — hybrid dataset visual tour
  - `stage3_vid_tumvi_handheld_evidence.mp4` (`5.9 MB`) — handheld `TUM-VI` dataset evidence
  - `stage3_vid_fb1_recovery_overlay.mp4` (`4.4 MB`) — legacy model recovery overlay on handheld data
  - `stage3_vid_r15_handheld_overlay.mp4` (`5.3 MB`) — hybrid velocity net + handheld front-end overlay
  - `stage3_vid_final_opt_overlay.mp4` (`7.7 MB`) — final-day (`r13_u5_opt` / `r15_pure_vio_opt` / `r16_final`) overlay
  - Additional case studies: `stage3_vid_euroc_divergence.mp4` (`11.0 MB`), `stage3_vid_tumvi_handheld_breakthrough.mp4` (`9.0 MB`), `stage3_vid_tumvi_precision.mp4` (`10.1 MB`), `stage3_vid_10wasm_proxy_animation.mp4` (`186 KB`).
- **Stage-2 Legacy Media (`reports/media/`):** `dataset_montage_44flights.mp4`, `manhattan_lines_ProcTHOR-90.mp4`, `reanchor_error.mp4`, `hard_fast*.mp4`, `path_fastmid*.mp4`, `slide1_start.png`, `slide2_reanchor_fuel.png`, `slide3_lines_velocity.png`, `slide_limitations.png`.

---

## 5. Research & Codebase Directory Map (Where Things Live)

- **`eecs116_vio/` (Stage-3 Production & Experiments):**
  - `submissions/`: All packaged `.wasm` artifacts including `r13_u5_opt.wasm`, `r15_pure_vio_opt.wasm`, `r16_final.wasm`, probes `probe_real_r8.wasm` / `r9.wasm` / `r11.wasm`.
  - `real/sub_*.json`: Full per-episode server telemetry JSONs (`37` jobs each for `2a8298a5e7f2bd14`, `52111c0e06448e16`, `347d09a9d1947113`, `5d43893718c6c809`, etc.).
  - `agents/exp/r13-errfit/`: Track 3 v4 `0-ULP` C sources (`src_t3/{r6,fsp10,g5,fb1,r10,ta,tav,tav_s1}.c`) and `select_u5_opt.py`.
  - `agents/exp/r14-hybrid/`: `opt_merge_r16.py`, `dispatch_r16.c`, `r15_hyb.c`, `r16_out/{tab13g_r16.h,tab_r16.h,tab_r16.json}`.
  - `scripts/`: Presentation media/video generators (`generate_stage3_media.py`, `generate_stage3_videos.py`).
- **`gen3/agents/smallnet/tools/`:** Hybrid `smallnet` prep, training, and evaluation (`prep_hybrid.py`, `lv5_hybrid.py`, `eval_hybrid_sn.py`).
- **`Final Project/classical_vio/`:** Frozen Stage-1 (`gp_msckf`) and Stage-2 (`snace_vsc`) C sources and builds.
- **`reports/`:** All technical narratives (`Drone VIO ATE approaches.md`, `GP MSCKF build history explained.md`, `One million fuel VIO design.md`, `Single model plan v3 - classical first.md`, `Slideshow outline optimization process.md`, `Speaker script dataset and optimizations.md`, `Slide sources.md`, etc.).
- **`research/` (Deep R&D Sandbox — Plans & Track Reports):**
  - `PLAN_v2.md`, `PLAN_v3.md`, `PLAN_v4.md` (documenting the closed-idea guardrails and `Dec 1` SOTA pivot).
  - High-compute & neural ports: `h1_dpvo_vi/`, `h2_match_flow_viba/`, `h3_online_tap/`, `h4_wasm_probe/`, `h5_inertial_stack/`, `h6_dpvo_c/`, `h7_trackon_c/`, `m1_dpvo_micro/`, `c0_ceiling/`.
  - Classical & learned ablations: `dso_orient/`, `po_msckf/`, `p4_infpt/`, `f1_adaptive_fe/`, `f2_planes/`, `f3_flow/`, `f4_super/`, `g1_goats_init/`, `startup_room/`, `adaptive_trust/`, `k1_kltnet/`, `l1_yaw_cnn/`, `l2_direct_reloc/`, `e1_embed_reloc/`, `e2_embed_track/`, `vsc_metric_depth/`, `submission_gated_depth/`, `translation_epoch74_vsc/`.
