# Plan v4 (user, 2026-12-01 late) — High-compute SOTA bake-off (lowest possible ATE)
Read PLAN_v2.md invariants + PLAN_v3.md (M1-Y, B149/sf80 server results, closed list) first.

## What changed
- The 5 M fuel ceiling is lifted. Hard caps: .wasm <= 128 MiB; fuel <= ~10-15 G/frame (10.2 G ran 24/24 on server); safe CPU wall-clock; poses strictly CAUSAL online from frame 0 (mid-flight start).
- Baseline / scale reference / frames 0-20 bootstrapper: sf80 = research/s2_iter/tav_s2.c + research/s2_iter/builds/s2_sf80_r{0,1,2}/flags.txt (wasm sha 682aee00, val749 3-rep weighted 0.3956). Server best is B149: 0.330 m @ 5.3 M (research/server_twin/s1b149_server24.json).
- Track 1 (line compass) is closed. Track 2 (dso_orient) closes after its current offline check unless it clears its gate.

## Shared evaluation (identical for all H tracks)
- pool61 = 22 val90 Rooms + 13 w13 + 26 rest26 Forest. Same definition as research/po_msckf (see REPORT.md, drive80.sh/bld80.py). Forest pool: research/p0b_forest_oracle/pool. Rooms: research/final_accum/pools/val90.
- Metric: causal unaligned ATE from frame 0, mean per flight. Report Rooms / w13 / rest26 and weighted = 0.5*Rooms + 0.5*Forest(all 39), each vs sf80 on the same flights (sf80 3 reps).
- Orientation-only candidates are scored through the M1-Y harness (research/m1_dpvo_micro/yr/yr_block2.c, mk_y2.py, bld_y.py, switch YR) injected into sf80.
- Report divergences: any flight with ATE > 2 m or NaN.
- Training data: train split and val flights only, excluding pool61 flights from training. NEVER raw/test/ or confirm_manifest.json.

## Resources
- GPUs: 0,1,2,4,6 are shared with another user's ~37 GB jobs. Stay <= 35 GB each and never touch their processes. 3,5,7 are free.
- CPU: 192 cores shared. <= 24 workers per track; keep machine load < 150.
- HF/torch caches: HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf, TMPDIR=/tmp. Public model and weight downloads are OK. Never send user or project info to external services.
- Python venv with torch: /data/backups/rganapa/Sebastian/venv-teacher (check; if a model needs extra packages, make a per-track venv under the track dir).
- Token-light: heavy work in nohup setsid scripts with done markers, one long until-loop wait, kill only by PID via ps|awk (never pkill -f). No git, no HF uploads, no submissions.
- Verify every named paper/repo exists and its weights are downloadable before investing. If one isn't available, say so and substitute the closest real equivalent; don't fake it.

## Tracks
- H1 research/h1_dpvo_vi (GPUs 0-3): fine-tuned DPVO with gyro-rotation patch init + DINO-VO-style patch-weight and inverse-depth prior heads, M1-Y scored (v0). v1: tightly coupled DPVO-VI (IMU preintegration in the BA, sf80 frames 0-20 bootstrap, DPV-SLAM proximity edges). Gate: weighted <= 0.22, w13 < 0.55, Rooms < 0.19, zero divergences.
- H2 research/h2_match_flow_viba (GPUs 4-5): one shared sliding-window VI-BA harness (10-15 KF, IMU preint, sf80 bootstrap) with front-ends JamMa, WAFT-t, FlowSeek, MEMFOF; RoMa v2 / UFM as a GPU ceiling reference only. Gate: beats sf80 by >= 6-8 cm (or beats H1 on Rooms/stability).
- H3 research/h3_online_tap (GPUs 6-7): Track-On-R / Track-On2 and AllTracker / AllTracker-Tiny, strictly causal; K1's 5 s survival benchmark first; >= 2.5x KLT survival -> feed into H2's harness.
- H4 research/h4_wasm_probe (4 CPUs): dummy-weight C/WASM SIMD128 forward passes (FP32 + INT8) at the 4 front-end shapes -> wasm MB, fuel/frame, wall ms/frame, viobench check + 1 flight; sets the safe keyframe rate.
- H5 research/h5_inertial_stack (4 CPUs, then GPU if signal): Step 0 forensics on sf80/B149 logs (t_d / R_ci / gyro-scale regression; frame-30 GT (v, b_g, b_a) startup oracle; a_xy vs v_xy rotor-drag check). Step 1: LBDU-VIO-style neural bias dynamics + adaptive noise; AirIO body-frame velocity prior.

## Objective (user, 2026-12-01 late): minimize unaligned ATE. Ignore claimed area / beating B149; fuel only needs to fit the hard caps.

## Decision rule
Pick the lowest-ATE architecture that fits 128 MiB and safe wall-clock (per H4). Add every passing H5 upgrade. Port only that stack to C/WASM SIMD128, verify on val749, then the user submits.

## C-first (user, 2026-12-01 late)
Everything that ships must be C (wasm32 SIMD128), with numbers matching the prototype. Training stays in PyTorch on GPU. Inference, BA/VI harnesses and filters move to C as soon as a prototype shows signal, with Python-vs-C parity < 1e-5 on poses (as in PLAN_v2). Run CPU-heavy eval loops as native C, not numpy, both to save cores and because that is the shipping code.
CPU limit: machine load < 200 (user, raised from 150). Use GPUs as much as possible (batched eval, GPU training) instead of CPU. Set OMP/MKL/OPENBLAS_NUM_THREADS=1 per worker.

## H-track results (2026-12-02 early)
sf80 pool61: R .257 w13 .965 r26 .575 W .481. H1 stock+gyro DPVO via M1-Y: W .380 (R .216 w13 .676 r26 .479), 2 Hz INT8-sim .399, 0 div. H1 v1 DPVO-VI + F1_SF>0.9 gate (Forest v1, Rooms M1-Y): W .353. Heads/fine-tunes no gain. H2 epipolar VI-BA failed -> sf80 track-cache bed. H3 no tracker >=2.5x KLT at 20 Hz; AllTracker-Tiny 4 Hz best deployable. H4: INT8 only, ~2 Hz KF, fuel/KF ~1.2xMAC. H5 nothing shippable; GT start oracle -7.6%. H6 = C port of stock+gyro DPVO (INT8, 2 Hz).
- H3: Track-On-R AUGMENT (sigC per-track sigma, S1_GRID_Y=12) in sf80: pool61 W .3966 vs .4808 (-8.4 cm, 3 reps, 0 div); w13 -27 cm, Rooms -2.1 cm. AllTracker-Tiny augment .447. Track-On-R 52M params, ViT-S path ~2 Hz in wasm -> rate test + distillation next.

## Server wall calibration (measured 2026-12-02; replaces earlier guess)
The server 'Wall/frame' figure is a MEDIAN. Same wasm run locally on one flight:
- probe: local median 2.08 ms (median fuel 13.5 M/frame) vs server 3.25 ms;
- B149: local 0.34 ms vs server 0.91 ms.
So the server is about 1.5-2.7x SLOWER than this host per frame, roughly 4-7 G/s. viobench limits: step_wall_seconds 60 s per frame, init_wall_seconds 300 s. Any total-episode time limit is unknown.
Budget: peak ≤ ~10 G/frame (proven on the server) → about 2-3 s worst frame on the server, far under the 60 s step cap. Mean fuel sets total runtime: 5 G/frame mean ≈ 1 s/frame ≈ 20 min per 1200-frame episode. Keep the mean ≤ ~3-5 G/frame until we know whether a total time limit exists.
Server note: submissions are paused while real-world data is added to the eval set; expect the episode set to change.

## Real-world guardrails (user, 2026-12-02)
Real-world episodes are being added to VIOBench. Targets: peak ≤10 G/frame, mean ~1.5-3.0 G/frame.
- Prefer pretrained real-world weights. Main path: pretrained Track-On-R, downscaled 224/160 inputs at clone-aligned 2-5 Hz. Backup: pretrained AllTracker-Tiny at 4-5 Hz.
- Any distilled student needs heavy sim-to-real augmentation (exposure, gain, gamma, blur, noise, contrast), plus real video if available.
- Learned startup priors (A2): conservative σ cap plus an innovation/consistency check; never raise their trust blindly.
- After the current sweeps and before finalizing the port: a sanity check on 3-5 public real-world VIO sequences (EuRoC/TUM-VI) for catastrophic failures only (A2 blowups, KLT under auto-exposure, strong_corner_share gate misfires).
- H7 research/h7_trackon_c: C/INT8 port of pretrained Track-On-R into sf80's augment path.
