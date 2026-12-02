# VIOBench Research Plan v2 (user, 2026-12-01) — Incubation + Server-Twin
Shared by all agents. Also obey research/paradigm_diag/BRIEF.md.

## Scoreboard
- Server best: r6_govb70 0.340 m @ 5.9 M (2.24% area). cal40 (p1a_spikes/builds/cal40_r0, sha 618d1b9c): val749 3-rep 0.4545 plain / 0.4382 weighted @ 5.89M, est. server ~0.372.
- Goal: decisively < 0.340 m and/or peak 4.5–5.5 M without losing ATE.

## Invariants
- TMPDIR=/tmp; HF_HOME/HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf; DataLoader num_workers=0 or _safe_workers(); /dev/shm full.
- NEVER touch raw/test/ or confirm_manifest.json. No submissions, no git, no HF uploads, no test split.
- Every feature behind a switch default OFF. Python-vs-C parity < 1e-5 before closed-loop C. viobench check before packaging.
- Peak fuel = max per-frame over all episodes: stagger heavy ops on non-pose-save frames / split across frames.
- GPUs: all 8 usable (user, 2026-12-01). GPUs 0,1,2,4,6 are shared with another user's ~37 GB jobs: stay ≤35 GB and leave their processes alone; 3,5,7 are free. Your assigned GPUs are in your prompt or latest message. CPU: 192 cores shared — ≤40 eval workers each.
- Token-light: heavy work in nohup setsid scripts with done markers; wait with one long until-loop; kill only by PID found via awk (never pkill -f).

## Closed — do not revisit
dt_queue, state kicks, CV blending, room startup tweaks (P2C), NEES/NIS sweeps, empirical Q/R, FEJ, Huber/Cauchy, adaptive trust, RIEKF, green channel, y4, retrained stock A2, iterated update, first-patch retracking, starved-frame boost (P1B), extra rotation KLT pyramid (P2B), gyro 2-pt RANSAC/caps/A2 gating (P2A), grid bucketing (P2E), frozen out-of-state landmarks (P3), skip-refill. Learned: translation CNN, metric-depth CNN, signed-residual heads, IMU-only nets, learned Kalman gain (D3), per-track pixel uncertainty (D1), end-to-end VIO (D4), A3 velocity net.

## Facts
1. Forest drift 94% yaw (P0B): true yaw cuts 13 worst Forest 1.383 → 0.541 m; tracks abundant (58–60 live).
2. Room revisits: oracle −5.3 cm weighted (Rooms 0.312 → 0.216) with stored keyframe pose cov + Mahalanobis gate; sparse 20-corner P3P failed on recall (1–6%) and tightness (9 cm vs 3–5 needed).
3. TA_MODE=3 caused server Forest blowups (1411ebe11cf3 1.05 m, 4fb55ea93a6f 0.925, 9f250c4f6691 0.506) vs g5 without TA 0.650/0.658/0.290.
4. fc2 trails r6_govb70 on server by ~3.5 cm at same 5.9 M.

## Lane 1 — incubation (3 iterations; never kill on v0 ATE)
v0 = target physical signal improves (yaw err on w13, revisit recall/pose err, track persistence); v1 = consistency/integration (cross-cov, handoffs, noise, NEES, null test: zero measurements ⇒ zero change); v2 = fuel staggering ≤5.9M, val90 3-rep → val749 3-rep. Kill only if v0 has no physical signal after debugging or v2 fails after tuning.
- P4 research/p4_infpt — infinity-point rotation updates (running).
- INC-1 research/inc_slam — in-state EKF-SLAM: 8–12 high-parallax long-lived landmarks, anchored inverse depth, full P_xl via delayed Givens-QR init; anchor-clone handoff; Forest w13+rest26 pool (research/p0b_forest_oracle/pool).
- L1 research/l1_yaw_cnn — gyro-warped (K R_gyro K^-1) frame pairs k=15–30 at 64×48 gray; tiny DW-sep CNN <450k MACs → residual δR (yaw) + log σ²; train on train flights with synthetic ±2–3° yaw drift augmentation; v0 offline val90 Forest δψ RMSE + bias; v1 EKF relative-rotation update with chi2; v2 C export, every 15–30 frames on non-pose-save frames.
- L2 research/l2_direct_reloc — PixLoc-lite: keyframes every 10–15 frames with 64×48 4-ch learned features (v0 baseline: 80×60 raw intensity) + coarse depth + pose & cov; tiny encoder <250k ops/frame trained on Room revisit pairs; coarse-to-fine GN; v0 on val90 22 Room flights (#4's 938-revisit benchmark): recall >40–50%, precision >98%, median <5 cm/1.5°; v1 Schmidt update + Mahalanobis gate, zero FPs on Forest/Warehouse; v2 stagger ≤0.35M/frame.
- L3 research/l3_xfeat_nano — HOLD until L2 v0 lands.

## Lane 2 — server twin research/server_twin
1. Build server_twin_24 (1:1) and server_twin_72 (top-3) from val749+train by matching the 24 server episode tables (g5, r6_trackage_m3, fc2_trackage_g7, r6_govb70) on scene, ATE, Sim3 ATE, RPE, drift/m, max fuel. Exact log-log claimed-area scorer + tail metric (mean of top-5 worst).
2. Diff r6ta.c vs fc2 (KLT, track counts, line weights, A2 schedule, noise defaults, compiler flags) to find the 3.5 cm. Re-bench cal40 TA_MODE=0 vs 3 on twin_72, watching Forest tail twins.
3. Zero-fuel online regime classifier (track count, Manhattan lines, corner density); per-regime TA_MODE, GOV_B/row caps, A2 cadence, line weight, noise floors tuned on twin_72 claimed area. Guardrail: val749 weighted must not regress > +1.5 cm vs cal40.
