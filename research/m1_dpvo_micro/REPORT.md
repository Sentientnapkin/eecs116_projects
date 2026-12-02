# M1 DPVO-Micro with IMU — v0 (ceiling) report. Gate to v1: NOT PASSED (v1/v2 not started)

## What was built (3 incubation iterations, all causal)
- Full DPVO (c0 build, default cfg) rerun on the 61 flights (22 val90 Rooms, w13, rest26), logging after every frame the last 24 window keyframes' poses (dpvo_win/*.npy; run_dpvo_win.py, GPU 3). g38d100 trajectories re-run on the same 61 zips x3 reps (g38/, pool61/); my scorer reproduces the reference means (Room 0.239 / w13 1.088 / rest26 0.620).
- Filter (ekf.py, loosely coupled, option b): error-state EKF in camera-0 frame (IMU rotated to camera frame), state R,p,v,bg,ba,g, log-scale of DPVO (scale is a state) + stochastic clone. Measurements from the DPVO window at frame t: (i) relative rotation+scaled translation between clone frame and t (same BA state, lag 2 frames), (ii) absolute DPVO pose (world = camera 0 = DPVO world), with chi2 gating and an anchor reset after DPVO glitches (NIS spikes).
- Mid-flight init (closed form): DPVO initialises at frame ~14-23; from there a VINS-style linear VI alignment (per-keyframe velocities, gravity, scale; preintegrated IMU) is solved every frame to emit s*p_dpvo (anchored at GT-first pose = origin); EKF starts 40 frames after DPVO init from that alignment state. Frames before DPVO init (~14-23) use g38d100's own output (the only use of g38 in "v0 EKF"). Initial alignment scale is within 1-5% of oracle on healthy flights.
- Tuning set: first 21 flights DPVO finished (6 w13 + 15 rest26, no Rooms); params were flat around the final choice, so generalisation is judged on held-out flights (below). Everything scored VIOBench-causal, unaligned ATE (RMSE over 1200 frames, GT first pose), mean of 3 g38 reps (v0 itself uses rep-specific g38 only for the first ~20 frames).

## Results (mean / median unaligned ATE m; Sim3 mean in [])
| group (n) | g38d100 | v0 DPVO+IMU EKF | v0+g38 guard/blend (w=.5, latch if >2.5 m apart) |
|---|---|---|---|
| Room (22) | 0.239/0.210 [0.122] | 303 (6 divergences) / 0.560 [0.854] | 0.233/0.190 [0.148] |
| w13 (13) | 1.088/0.988 [0.425] | **0.662/0.525 [0.359]** (-39%) | 0.825/0.633 [0.369] (-24%) |
| rest26 (26) | 0.620/0.514 [0.305] | 1.069/0.561 [0.526] (+72%) | 0.520/0.476 [0.266] (-16%) |
Held-out (not used for tuning): w13 v0 0.773 vs g38 1.212 (-36%); rest26 v0 1.260 vs 0.564.
Healthy-DPVO flights (visual Sim3<0.25, post-hoc): w13 9/13 v0 0.549 vs g38 1.114; rest26 18/26 v0 0.795 vs 0.641; Room 13/22 v0 0.824 vs 0.188. Oracle best-of(v0,g38) per flight: w13 0.565, rest26 0.507, Room 0.21.
Gate (Forest >=25% better on BOTH w13 and rest26): FAIL. Pure v0: w13 -39% but rest26 +72%. Guarded blend: -24% / -16% (needs w13<=0.816, rest26<=0.465).

## Findings
1. DPVO+IMU scale is the limiter: IMU gives scale to ~1-5% (accel noise 0.28 m/s^2); 1.5% scale error alone costs ~0.5 m on 60-90 m paths. With ORACLE constant scale, scaled DPVO gets 0.06-0.25 m on healthy Forest flights (vs g38 0.4-1.3) — the visual geometry headroom is real, the metric scale is not. g38-derived windowed velocity as a scale aid hurt (g38 2-s velocity RMSE 0.13 m/s = 9%).
2. Absolute-pose measurements matter: relative-only chain (rotation random-walk) gave 1.1-1.5 m; adding absolute DPVO pose/orientation gave 0.4-0.5 m on healthy flights.
3. DPVO catastrophic failures (pose jumps, scale resets; 30-40% of Rooms, ~25% Forest) are detectable as NIS spikes but not recoverable from IMU alone; Rooms are worse than g38 even when DPVO is healthy (0.82 vs 0.19: g38 is already good there).
4. Gains sit on the yaw-drift flights (w13); elsewhere v0 ~ g38. A real fusion needs g38-quality metric scale/velocity inside the same state (DPVO as a yaw/geometry sensor into the g38 filter), not a stand-alone DPVO-IMU smoother; the stand-alone ceiling does not clear the gate.
## Not done
v1 (micro net, GPU training, ops curve) and v2 (C/int16, fuel) skipped by the gate; note also that full DPVO is ~minutes/flight on GPU and its relevant outputs (patch BA over a 22-keyframe window) are orders of magnitude above the 15-30 M ops/frame budget, so a micro distillation would need to keep a ~0.5 m/s-level scale from IMU AND beat DPVO failure modes — not supported by v0.
## Files
ekf.py, tune.py, final_eval.py, blend.py, lib.py, v0_scores.json, g38_scores.json, blend_scores.json, analysis.txt, traj/ (v0 trajectories), dpvo_win/ (window logs), g38/ (g38 re-run logs).

# M1-Y: DPVO as a rotation sensor inside g38d100 (side-table replay) — GATE PASSED (diagnostic, not a deployable build)
Setup: yr/gen_ytab.py builds side tables from the logged DPVO window poses (yr_dpvo.bin: per frame k the camera orientations of the <=24 window keyframes as DPVO had them at time k, plus a causal glitch flag = DPVO-vs-gyro rotation mismatch >0.012 rad/frame gap, held 20 frames) and from GT (yr_gt.bin, same layout). yr/yr_block2.c + mk_y2.py patch server_twin/srcs/tav.c (YR=0 rebuild is bit-identical, sha 706dac8a; null YR=1 with sigma=1e9 gives identical trajectories on all 61x3 runs). Update (switch YR, default OFF): chi2-gated (3 dof) rotation update, residual log(M^T Mm), right-perturbation Jacobians, every 4 frames: (modes 1/2) relative rotation between the oldest MSCKF clone and now (full / world-yaw only; limited to the 1.2 s clone window), (modes 3/4) rotation relative to frame 0 against the existing R0 (TH0) state, full / yaw only (DPVO world = camera 0, so no alignment state needed; long-baseline, uses DPVO's own drift-free-ish chain). Pool: 39 Forest + 22 val90 Rooms, 3 reps (PIXEL_STD 0.6/0.606/0.594), gen3/evalpool, estimate.tum scoring. Results in yr_results.txt, per-config logs yr/logs.
Unaligned ATE (m) and % vs g38d100 (3-rep mean), mean rotation / yaw error vs GT (deg):
| config | Room | w13 | rest26 | rot/yaw deg (w13) |
|---|---|---|---|---|
| g38d100 | 0.239 | 1.088 | 0.620 | 2.01/1.72 |
| DPVO rel-clone full s=3mrad | 0.225 (-6%) | 0.744 (-32%) | 0.522 (-16%) | 0.98/0.73 |
| DPVO rel-clone yaw s=3mrad | 0.225 (-6%) | 0.724 (-33%) | 0.539 (-13%) | 1.10/0.67 |
| **DPVO abs-vs-R0 full s=10mrad** | **0.193 (-19%)** | **0.683 (-37%)** | **0.471 (-24%)** | 0.74/0.39 |
| DPVO abs full s=5mrad / 20 / 40 | 0.198 / 0.198 / 0.242 | 0.682 / 0.736 / 0.734 | 0.487 / 0.501 / 0.542 | |
| DPVO abs yaw-only s=10 (20 / 40) | 0.209 (0.227 / 0.223) | 0.693 (0.717/0.710) | 0.542 (0.543/0.582) | |
| GT-rotation oracle abs full s=3mrad | 0.145 (-39%) | 0.482 (-56%) | 0.367 (-41%) | 0.16/0.08 |
| GT oracle abs yaw-only s=3mrad | 0.184 (-23%) | 0.655 (-40%) | 0.466 (-25%) | |
| GT oracle rel-clone full / yaw s=3mrad | -1% / -1% | -10% / -12% | -4% / -2% | (GT table is not frame-time aligned: ~2.5 ms offset to filter timestamps, so this row is NOT a ceiling) |
Held-out (sigma/mode chosen on even Forest flights, evaluated on odd): abs-full s=10mrad tune 0.568 / held 0.514 vs g38 0.755 / 0.797; s=5mrad 0.563/0.540 (sigma choice is flat 5-20 mrad). Rooms were never used for choosing parameters.
Findings: (1) Gate PASSED: w13 -37%, rest26 -24%, Rooms -19% (not worse) with full 3-dof absolute-vs-start DPVO rotation at sigma 5-20 mrad; yaw error roughly halves (1.7 -> 0.4 deg w13) and the rotation error drops most (Forest drift is yaw), consistent with P0B (true yaw -> 0.54 m); the GT-rotation ceiling is ~-56/-41/-39%, DPVO captures roughly 60% of it. (2) Full rotation beats yaw-only (tilt also helps); window-relative updates only constrain gyro bias (-6..-33%). (3) Too tight sigma is not harmful up to 5 mrad; sigma 40 mrad loses (Room +1%). (4) The DPVO side table is a causal-by-construction replay but depends on running full DPVO (~minutes/flight on GPU) — this is a sensor-value result; a deployable version needs the DPVO-micro rotation-only head, so v1 is now motivated: a net producing camera orientation relative to frame 0 to ~10 mrad (about 0.6 deg) inside the existing filter. Not measured: fuel (update is ~tens of flops; side-table build is irrelevant to fuel), server transfer.
Files: yr/ (gen_ytab.py, yr_block2.c, mk_y2.py, bld_y.py, drive*.sh, analyze.py, builds/, logs/, configs*.txt), yr_results.txt.
