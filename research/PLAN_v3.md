# Plan v3 (user, 2026-12-01) — tracks unlocked by g38d100
Read PLAN_v2.md (invariants, closed list, incubation rule) and paradigm_diag/BRIEF.md too.

## New server best: g38d100 0.339 m @ 4.8 M (p95 3.3 M), sha 706dac8a
- Full 24-ep table: research/server_twin/g38d100_server24.json; previous best r6_govb70_server24.json (same dir).
- Rooms 0.2785→0.2242 (−5.4 cm), Warehouse +2.9 cm, Forest +7.7 cm (1411 +0.40, 616b +0.23, 4fb5 +0.21). Rooms-of-g38 + rest-of-r6 = 0.313.
- Server fuel ≈ 0.83 × local peak. ~1.1 M peak headroom under 5.9 M.
- BASE for all new tracks: research/server_twin/srcs/tav.c with flags
  "-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 P1A_CAL=1 VVP_DEFER=0 TA_MODE=0 GOV_B=3.8e6 DETECT_MIN_SCORE=100"
  (build helper research/server_twin/bld.sh / mk.py; 3 reps via PIXEL_STD 0.6/0.606/0.594). Verify rebuild sha 706dac8a first.
- Evaluation: server twins research/server_twin/pools (twin_72 / twin_24, members twin_members_v2.json), val90 (research/final_accum/pools/val90), Forest pool research/p0b_forest_oracle/pool (w13 + rest26), val749 (gen3/pools/val749) 3-rep guardrail. Score with research/wscore.py and research/server_twin/twin_score.py. Compare vs g38d100 builds (research/server_twin/builds/g38d100_r{0,1,2}).
- SHARED GAIN SCORER (use only this): research/server_twin/twin_score3.py — scene-calibrated twin_72 mean, server fuel = twin local peak × 0.866 (g38d100 → 4.8 M). g38d100 reference gain 2.31 (server actual 2.301). twin_score.py / twin_score2.py are obsolete.
- Running elsewhere (don't duplicate): server_twin agent = conditional weak-corner fallback (DETECT 1000 normally, weak only when live tracks low), GOV_B 4.2–5.5e6 sweep, strong-first row priority + weak-corner σ inflation. room_rpe_forensics agent = gate audit on 3cc7fd3d0bae twins.

## Tracks (each under the 3-iteration incubation rule)
- F1 research/f1_adaptive_fe — image-conditioned adaptive front-end controller: 5–6 near-zero-fuel per-frame stats (contrast quantiles, gradient energy, active cell coverage, KLT survival rate, line count, live tracks) → tiny fitted controller (linear / ≤30-param MLP, fit offline on train+val749-minus-twin flights) outputting per-cell corner threshold, max update rows, weak-corner noise scale. Goal: g38 Room gain + r6 Forest cleanliness (~0.313 composite).
- F2 research/f2_planes — Rooms: (a) quick re-audit of #4 relocalization (P3P) point density on g38d100 Room keyframes (pts/keyframe, P3P inliers, recall) and re-run the L2 replay harness (research/l2_direct_reloc rl_block.c etc.) if density jumped; (b) MSCKF point-on-plane constraints: online wall/floor plane fit from triangulated points, plane in state or as constraint, project noisy wall points onto plane.
- F3 research/f3_flow — Forest: depth-free optical-flow / homogeneous constraints (bearing + rotation-compensated flow rate constrain body velocity without depth) for short-lived (0.5–1.5 s) and low-parallax tracks the MSCKF drops/mis-triangulates. Target calm-RPE Forest drift (616b85ed75c0, 4fb55ea93a6f, 1411ebe11cf3, ea5ede02321a twins). Prototype on Forest pool w13+rest26.
- F4 research/f4_super — (a) SUPER-style sensitivity-based information weighting from Jacobians/residuals/landmark dispersion already computed (log vs error on val90 first); (b) 6–8 keyframe fixed-lag GN smoother (keyframes every 5–8 frames, Schur-eliminated landmarks) using the fuel headroom — Python oracle on w13 first; adaptive bias process noise during degraded stretches.

## Closed permanently (user, 2026-12-01 evening) — do not revisit
C0, K1, E1, E2, F1, F2, F3, F4, P4, INC-1, L1, L2, S1-lean (0.3–1.5M corner), Room loop closure. No small learned trackers / DPVO shrinking.
Next if M1 yaw replay passes OR fails: research/po_msckf/ (classical multi-keyframe rotation-only update via M1's harness, or pose-only MSCKF / POPL-KF), 3-iteration rule, only after S1 frees CPU.

## M1-Y result (2026-12-01 ~18:00 PST) — rotation sensor value is REAL
DPVO camera orientation RELATIVE TO FRAME 0 injected every 4 frames (σ=10 mrad, full 3-dof, chi2 gate) into g38d100 (harness research/m1_dpvo_micro/yr/yr_block2.c, mk_y2.py, bld_y.py; switch YR): Room 0.193 vs 0.239 (−19%), w13 0.683 vs 1.088 (−37%), rest26 0.471 vs 0.620 (−24%); w13 yaw err 1.72°→0.39°. Held-out (odd flights) holds. GT-orientation oracle (σ 3 mrad): −39/−56/−41%. Short relative rotations (10–40 frames) are much weaker — the value is drift-free long-horizon orientation, needed to ~10 mrad.
## Next track (launch when S1 frees CPU): research/po_msckf/ — pure C, no neural net, 3-iteration rule
Goal: produce a causal camera-orientation-vs-frame-0 estimate good to ~10 mrad from g38d100's own data, feed it through M1-Y's validated harness. Candidates: (1) rotation-only keyframe chain: long-lived/distant KLT tracks + VP/Manhattan lines across a keyframe graph (keyframes every 10–40 frames, re-anchored to older keyframes when overlap exists), small rotation-only GN; (2) pose-only MSCKF / POPL-KF residuals on clones for far + short tracks. v0: offline orientation-error vs GT (target ≤10 mrad median at 30–60 s) on Forest pool + val90 Rooms, then replay through YR harness; v1 NEES/σ calibration + null test; v2 fuel ≤ server-est 5.9M, twin_72 (twin_score3) + val749 3 reps vs g38d100.

## S1 result (2026-12-01 ~19:00 PST)
Winner B149 (s1_sweeps/final/s1B149_r0, sha 6527cf95, HF fc2_ta0_s1b149.wasm): twin_score3 gain 2.605 vs 2.38; val749 3-rep weighted 0.4040 vs 0.4112 (R/W/F 0.301/0.416/0.597 vs 0.277/0.457/0.634), local peak 6.16M. Other twin-top basins overfit (val749 0.443-0.457, Rooms 0.37-0.39). Lean floor ~1.2M median fuel; uncapped 12-20M buys only ~3 cm. Flagged for Slot 2.

## B149 SERVER (Slot 2, 2026-12-01 19:39 PST): 0.330 m @ 5.3M, 2.37% area — NEW BEST
R/W/F 0.260/0.274/0.527 (g38d100 0.224/0.280/0.628). Room loss = bffcea9dd795 0.405->0.834 only (Sim3 improved); Warehouse = c31ed49113cd 0.373->0.583 only. Server fuel = 0.86x local peak. Table server_twin/s1b149_server24.json. s3g46 DROPPED permanently. po_msckf rebased onto B149.

## Next tracks (user, 2026-12-01 ~20:45 PST), base sf80 (s2_iter/tav_s2.c, sha 682aee00, val749 0.3956)
- Track 1 (po_msckf/): line-segment horizontal Manhattan compass reusing line_detect + gravity leveling (<=6 mrad, <0.4M, off in Forest) + OC-EKF yaw nullspace on edge/line/VVP updates (NEES 2.3-3.1x -> ~1). Gate: beat sf80 by >=2.0 cm val749 or >=10% R+W w/o Forest loss, srv-est <=5.5M.
- Track 2 (dso_orient/): classical sparse direct photometric BA (48-64 DSO patches vs host keyframe, 6-8 KF over 4-8 s, Schur GN + gyro prior), no NN. v0 gate: w13 60 s median yaw <=0.85 deg AND M1-Y YR injection beats sf80 on w13+rest26, Rooms unchanged. v1/v2: <=1.5M amortized, or justify 7-10M.
- Track 1 CLOSED (v0+debug): tav lines too few (3/frame Rooms); OC on edge/line/VVP hurts Room/WH (+28/+131%); half-res long-segment compass 15-31 mrad (worse than sf80 own 8-14), Forest gate works (0/39). Offline LSD 4.5 mrad needed ~190 full-res segs/frame.
- Track 2 dso_orient CLOSED (v0 fail): deployable photometric BA yaw worse than sf80 (w13 60 s 2.55 vs 1.70 deg); oracle w/ GT positions 0.46 deg but diverges ~1/3. Filter translation error (5-10 cm/KF) leaks into rotation -> rotation-only BA on fixed filter positions cannot work; needs joint pose BA.
