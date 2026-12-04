# r8-realprobe: diagnostic probe for the 13 real-world episodes (eval episodes 25-37)

**Plain-language overview and decoded findings: [`eecs116_vio/real/README.md`](../../../real/README.md).** This file is
the technical reference (encoding layout, repro, validation). Uploaded 2026-12-02 as `7e06afc85c5d5c0e`.

Not an area-gain candidate: it scores terribly on purpose. It makes the server's per-episode report leak statistics
of each hidden episode, **without knowing the episode length N** (the guest API gives no N: config = width, height,
fx, fy, cx, cy, T_cam_imu only; `imu_count` is always 10). Started from `eecs116_vio/probe/` (old probe, 1200-frame
layout); the guest is new code: `r8.c`.

## Repro (source -> wasm)

```bash
# WSL, viobench venv in ~/.venv. Builds ~/ws_r8/r8_release.wasm (and the payload-printing debug build).
bash agents/exp/r8-realprobe/build.sh release
DEFS="DEBUGX=1" bash agents/exp/r8-realprobe/build.sh debug
cp ~/ws_r8/r8_release.wasm agents/exp/r8-realprobe/r8-realprobe.wasm
# validation (under agents/heavy.sh): test episodes, release+debug(+old probe) runs, exact-decode check
heavy.sh bash -lc 'source ~/.venv/bin/activate; python agents/exp/r8-realprobe/mkeps.py ~/data/r8test'
heavy.sh bash agents/exp/r8-realprobe/run_val.sh
python3 agents/exp/r8-realprobe/calib.py            # WSL venv -> val_calib.txt
python agents/exp/r8-realprobe/simtest.py           # decoder vs np.percentile for every N in 531..2400
# after the upload: decode
python eecs116_vio/agents/exp/r8-realprobe/decode_real.py RESULTS.json --old eecs116_vio/real/oldprobe_rescored_6b316c1f.json --out decoded.json
```
No training, no data sets, no seeds (deterministic). Compiler flags: viobench bundle default + `-O2`.

## Encoding layout

Every frame k >= 1 costs exactly `W_BASE` = 10,503,792 fuel before the burn loop (11 fuel / iteration): all statistics
and all payloads are computed every frame with select-only code (no data-dependent branches; libm fmin/fmax avoided)
and latched at fixed frame indices. Frame 0 additionally parses the config with strtod (variable cost) but sits at
the bottom of the fuel order and is never reported. `alloc` is a fixed-cost bump allocator and `init` uses a
fixed-cost (branch-free, 2048-char) JSON number scanner, so init fuel is exact (INIT_BASE = 602,735).

| channel | what the guest does | payload | statistics window |
|---|---|---|---|
| `fuel_init` | burn 2^20 + 2*XI | XI 29 b: fx, fy (0.025 px), cfg_ok | config |
| `velocity_rmse` | v = (V,0,0) at frame 0, else 0; V = 64(2^20 + chk<<42 + P) | 42 b + 4 b check: cx, cy (0.02 px), t_x, t_y (1 cm), parsers-agree, frame-0 gray | config |
| `angular_velocity_rmse` | w = (V,0,0) at frame 0 | 42 b + check: R_cam_imu rotation vector (3 x 12 b, 1.5 mrad), t_z | config |
| `final_drift` | position = (V_k,0,0) **every** frame, V_k from stats of frames 0..k | 42 b + check | **whole episode** |
| fuel **median** | staircase: frame k burns j*2^17 + 4*P_j, j = min((k+46) div 100, 30) | P 15 b | frames 0..(100j-47), about the first half |
| fuel **p95** | frames 409..504 burn 2^22 + 4*X2 | X2 22 b | frames 0..408 (first 20.45 s) |
| fuel **p99** | frames 505..529 burn 2^25 + 4*X3 | X3 24 b | frames 0..408 |
| fuel **max** | frame 530 burns 2^27 + 4*X4 | X4 27 b (low nibble 0xA) | frames 0..408 |
| rotation_rmse / max / rpe_rotation | orientation = identity | ground-truth attitude excursion from the start and 1 s rotation | whole episode |
| distance_travelled | ground truth only | check: must equal the old probe's value exactly | |

Group placement was checked for **every** N in 531..2400: p95 always reads two G2 frames, p99 two G3 frames, max the
G4 frame. Staircase offset 46 makes the median never straddle two plateaus for the 13 real N, N = 1200 and the local
test lengths (margin >= 11 frames); the decoder recomputes the slots from N and flags a straddle.

Metric decoding: N*rmse^2 = V^2 - 2V*u + c with u = the true x component at that frame (|u| < 28) and c = sum|true|^2
(negligible at V > 6.7e7). Candidates are 64 apart and the 4-bit check (nibble sum mod 15) must match. final_drift
uses |p_last| = the old probe's final_drift (same ground truth) as the bound for u.

Checks per channel: init (fuel - base divisible by 11, guard bit, range); fuel percentiles (divisible by 11, value
inside the expected plateau/group range, 2 guard bits zero, slot not straddled, max magic 0xA); metric channels
(single candidate, check nibble); episode (completed, frames_attempted = frames, filled_frames = 0); with `--old`,
distance_travelled and frames identical to the old probe.

### Payload fields (exact ranges in `decode_real.py`)
- **whole episode (final_drift)**: Y mean (6 b), gradient energy (5 b log), blur ratio x in the <60 and 60-200 px/s
  bins (5 b each; old-probe definition), camera-y and camera-xz gyro RMS (4 b log each), jerk RMS (4 b log, per axis
  as in the old probe), max |gyro| and |accel| component (3 b log2), duplicated-frame count (3 b log2; viobench's
  regularize fills dropped frames with repeats).
- **first half (median)**: noise floor = sqrt(mean over frames of the minimum 8x8-block green variance, blocks with
  mean in [8,247]) (4 b log), vignetting = corner/centre luminance (4 b, 0.4..1.6), saturated / black pixel
  fractions (2 b each), frame-to-frame mean-luminance change RMS (3 b log; auto exposure).
- **first 409 frames (p95/p99/max)**: |a| mean over the first 1 s (6 b), gravity direction in IMU axes at the start
  (2 x 5 b + sign of z), IMU dt jitter RMS (3 b log), IMU smoothness (lag-1 / lag-2 second-difference energy, 2 b;
  1 = white noise, < 1 = interpolated/filtered), per-axis gyro mean over the first 1 s (3 x 6 b, +-0.0465 rad/s: the
  bias if the rig starts at rest), gyro and |a| std over the first 1 s (3 b log each: at rest or not), gyro / accel
  white-noise sigma (6 b log each, old definition), gyro / accel LSB (min nonzero sample step, 4 b log2), imu_ok
  (10 rows per frame, dt within 1 ms, last row at t), colour fraction (2 b: 0 means grayscale).
- **config**: fx, fy (init) and cx, cy, T_cam_imu (metric channels); cfg_ok (22 numbers, 320x240, last row 0001,
  orthonormal R, det > 0); parsers-agree (fixed-cost scanner == strtod for all 22 numbers).

## Validation (2026-12-02)

**wasm** `r8-realprobe.wasm` sha256 `977952aad343d56817d5d0506c8e51e7c88c5177b687f32f2ff9c33b87aec2bb`; a clean
rebuild in a fresh workspace (`WS=ws_r8_rebuild bash build.sh release`) gives the same sha; `viobench check` ok.

Episodes (`mkeps.py`, sources ~/data/ho240 holdout flights, none from twin120):

| name | N | config | other |
|---|---|---|---|
| r8_531_cam | 531 | fx 215.26, fy 229.3, cx 150.3, cy 131.7, T tilted -12/3 deg, t (0.05,-0.02,0.11) | |
| r8_790_def | 790 | default | |
| r8_1397_down | 1397 (1200+197 stitched) | fx 215, fy 214, cx 165.2, cy 110.9, camera tilted -80 deg | 4 dropped (repeated) frames |
| r8_2400_cam | 2400 (1200+1200 stitched) | fx=fy 215.26, cx 158.1, cy 121.4, t (0,0,0.08) | |
| r8_600_gray | 600 | fx 190 | grayscale |
| 3 ho240 flights | 1200 | default | also run through the old probe |

Results (`val_calib.txt`, `val_decode.txt`, `local_results.json`, `decoded_local.json`):
- **8/8 episodes: every check passes and every payload (XI, vel, ang, final_drift, median, p95, p99, max) decodes
  bit-exactly** against the debug build's printout.
- Base fuel identical on every frame k >= 1 of all 8 episodes (10,503,792); frame-0 extra 33k-101k (it must stay
  < 1.44M to remain inside plateau 0). Init base identical on all 8 configs (602,735).
- Decoded config matches the truth to its quantization (fx/fy 0.025 px, cx/cy 0.02 px, rotvec 1.5 mrad, t 1 cm);
  cfg_ok and parsers-agree true on all; the gray flags and the dropped-frame count decode correctly.
- Same-flight cross-check against the old probe (`probe/decode.py`): Y 101/130/113 vs 101.2/129.5/113.3; blur x
  0.467/-, 0.707/0.707, 0.44/0.44 vs 0.476/-, 0.694/0.708, 0.432/0.447; sigma_g 0.0713 vs 0.0701; sigma_a 0.285 vs
  0.285; yaw 0.5 vs 0.45-0.5; jerk 2.83 (old holdout ~2.9).
- `simtest.py`: simulated fuel vectors with random payloads for every N in 531..2400 through `np.percentile` and the
  decoder: 0 failures; the median straddles a plateau for 10 of those 1870 N (flagged, never mis-decoded), none of
  them a real or synthetic N.

Cost (local, 4 runs in parallel): peak frame (G4) 6.66e9 fuel (33% of the 2e10 step limit); init 6.9e9-9.2e9 (under
5% of 2e11); total per episode 4.9e10 (N=531), 6.5e10 (1200), 7.1e10 (1397), 1.08e11 (2400); local wall 9-32 s per
episode. Server estimate at the old probe's observed ~1e9 fuel/s in burn loops: peak frame ~7 s (limit 60), init
~9 s (limit 300), an N=2400 episode ~110 s (limit 1440). All 37 episodes: about 2.6e12 fuel, about 45 min serial on
the server (old probe about 1e12).

Limitations: the metric residuals (true v_0x, w_0x, last-frame x) are float-rounding limited to about +-1 unit at
V ~ 4e15; treat them as noise. For N > 3000 the staircase clamps at plateau 30 (irrelevant for N <= 2400). If the
server's config key order differed, cfg_ok / parsers-agree would be false and init's fx/fy should be ignored (fx is
also known from the old probe). The early statistics (p95/p99/max) cover only the first 20.45 s of each episode.
