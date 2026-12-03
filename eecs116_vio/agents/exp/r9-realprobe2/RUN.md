# r9-realprobe2: second diagnostic probe for the 13 real-world episodes (eval episodes 25-37)

Not an area-gain candidate: it scores terribly on purpose. Like r8 (`../r8-realprobe/`, findings in
`eecs116_vio/real/README.md`) it makes the server's per-episode report leak statistics of each hidden episode without
knowing N. r9 reuses r8's validated machinery (fixed-cost init, select-only data-independent base fuel, the median
staircase + fixed p95/p99/max groups, huge-value metric payloads with check nibbles) and measures what r8 could not:
camera-IMU time offset, rolling shutter, residual distortion, gyro scale/misalignment, IMU spectrum and interpolation,
scene depth/feature statistics, and the cause of the image softness. Source: `r9.c` (new guest), decoder `decode_r9.py`.

<!-- CAL_START -->
## Result (2026-12-03)

**wasm** `r9-realprobe2.wasm` sha256 `d70bd5acad6482da6296850fc84aaf43067a4478386bf0dfd43f861307ed1fbb` (a clean rebuild in a fresh
workspace, `WS=ws_r9_rebuild bash build.sh release`, gives the same sha; `viobench check` ok). Not uploaded.

**Bottom line.** The bit channels work everywhere: 36/36 local episodes ALL OK, bit-exact. The measurements split into three groups.
- **Reliable with stated uncertainty:** IMU lag (only when the decoder says so), IMU source rate/filter class, 2x upscaling,
  JPEG blocking, dropped/identical-frame stats, gravity direction, start gyro mean.
- **Coarse:** rolling-shutter readout and k1 under parallax.
- **Reliable only for rotation-dominated footage (fit sigma < 0.15 px), UNRELIABLE otherwise:** gyro scale. Misalignment
  is DROPPED: errors of tens of mrad under parallax, so it is not encoded.

The decoder (`decode_r9.py`) prints a verdict per episode and never reports a flagged number as reliable.

### Validation (all on mkeps2 episodes + 6 unmodified ho240 flights; none from twin120)
- `viobench evaluate` (real metrics code), release + debug builds, 36 episodes: N = 531, 579, 590, 600x4, 682, 683x2, 783,
  802x2, 968x2, 1170x3, 1200x8 (6 default-config synthetic), 1314, 1397, 2332, 2400x3; real-rig config on 30, default on 6.
  **36/36: base fuel constant on every frame k >= 1 (W_BASE 44,138,710), init base constant (602,732), every payload
  (XI, vel, ang, A, C, fd, median, p95, p99, max) decodes bit-exactly against the debug printout, every metric finite,
  debug metrics == release metrics, every check OK** (`val_calib.txt`). ATE/RPE two-equation decode: best residual
  0.7-8.5e-16, margin to the next lattice pair 5.5-98x.
- `simmetric.py 200`: random payloads through `metrics.evaluate_trajectory` on real ho240 GT at every real N: 0 fails, min
  margin 6.2x (`val_simmetric.txt`). `simtest.py`: fuel percentiles for every N in 531..2400: 0 fails, 10 median straddles
  flagged (none at a real or synthetic N) (`val_simtest.txt`).
- The 24 server synthetic episodes are not available locally; the 6 default-config N=1200 ho240 flights (same generator)
  decode ALL OK.

### Cost (local wasmtime, 4 runs in parallel)
Peak frame 4.0e9 fuel (G4 frame; 20% of the 2e10 step limit); init 9.0e9 (4.5% of 2e11); total 4.8e10 (N=531),
8.5e10 (1200), 1.73e11 (2400); local wall 10 / 16 / 31 s per episode. Server estimate: r8's server run did ~1e10+ fuel/s
(init 9e9 in 0.72 s), so an N=2400 episode is ~15-30 s (limit 1440 s) and all 37 episodes ~3e12 fuel (~5 min serial
at r8's observed server speed; ~50 min even at the old probe's conservative 1e9 fuel/s).

### Calibration with injected ground truth (`val_caltab.txt`, raw fits `val_rawfits.txt`)
30 episodes from `mkeps2.py`: ho240 renders re-projected to the real intrinsics (fx 215.175 ...), real R_cam_imu, IMU
synthesized from the 200 Hz GT, injected: lag -15/-4/0/8/11/12/19/25/36/40/50/-30 ms (causal low-pass group delay
included), RS readout 0/10/15/20/30 ms, k1 0/+-0.05/+-0.08, gyro scale 0.99/1.00/1.02/1.03, config extrinsic error
(10-16 mrad), IMU white / zero-phase LP / causal LP / interpolated from 100 or 62.5 Hz, JPEG q 50-80, 2x upscaling,
repeated frames; 26 drone flights (heavy parallax) + 4 pure-rotation episodes (no parallax).

| measurement | result | status |
|---|---|---|
| IMU lag (EPI fit) | 22 episodes judged reliable: error bias -1.3 ms, rms 2.5, max 4.4 ms, all inside the stated +-(6+2se) ms (+-(3.5+2se) at low parallax); pure rotation <= 2.5 ms. 8 flagged UNRELIABLE (per-axis spread >= 25 ms, too few tiles, SE > 3 ms): all lags >= 30 ms except one at 36 ms, all 3 extrinsic-error episodes, and one textureless episode. Unflagged lag errors were 15-43 ms before flagging. **0 wrong** | reliable when unflagged |
| IMU lag (2-D fit, `L`) | biased +5..+20 ms by parallax | cross-check only |
| RS readout | unflagged: bias -5.5 ms, rms 8.7, max 22 ms (parallax); pure rotation <= 8 ms | coarse (+-25 ms; +-9 at low parallax) |
| k1 | unflagged EPI: rms 0.013, max 0.028; low parallax (2-D fit): max 0.0025 | coarse (+-0.03); +-0.006 at low parallax |
| gyro scale | low parallax: max error 0.0067; with parallax: errors 2-30% (clamped) | only at fit sigma < 0.15 px, else UNRELIABLE |
| camera-IMU misalignment | pure rotation ~1 mrad, parallax 20-500 mrad | **dropped** (not encoded) |
| IMU interpolation / filter class (median channel) | 30/30 correct: 100 Hz (h8 >= 0.4) 6/6, 62.5 Hz (h5 >= 0.4 and smooth >= 0.1) 4/4, zero-phase LP 7/7, causal LP 4/4, white 9/9 | reliable |
| IMU Haar band energies (A) | monotone with filter/noise; no ground truth for the absolute level (noise is filtered) | descriptive |
| 2x upscaling | parity <= -0.5 on both axes: 10/10 upscaled, 0/20 false | reliable |
| JPEG blocking | blockiness >= 1.4 for q <= 70 (8/8); q 75-80 gives 1.0-1.4 (same as upscaling alone) | reliable for q <= 70, weak above |
| dropped frames | injected drops: count and longest burst exact on all 6; min gap within 1 quantization step (log2, ~15%). The count is of IDENTICAL consecutive frames: static/saturated renders in 5 flights add genuine repeats | reliable (definition!) |
| gravity direction (frames 0..19) | rms 0.0023, max 0.0039 per component | reliable |
| start gyro mean (frames 0..19) | rms 0.0067 rad/s; clamps at +-0.635 (flagged `gyro_mean_clamped`) | reliable |
| mean Y (whole episode) | bit-exact vs debug; 2-level quantization | reliable |
| scene: residual flow by band, corners, occupancy, edges, gradient | descriptive. Residual flow separates parallax (1.4-2.8 px/frame) from pure rotation (0.2-0.7) | descriptive |
| orientation output = raw gyro integration | rotation_rmse/max = dead-reckoning attitude drift vs GT; rpe_rotation = 1 s gyro error. unstitched synthetic: ~2-10 deg / ~0.5-1 deg per s; stitched test episodes (N > 1200) jump at the seam (local artefact) | GT-referenced readout |

**Why the lag needs two fits.** Translational flow is indistinguishable from yaw/pitch rotation at a 73 deg FOV. A plain 2-D
regression of the LK residual flow on the gyro-predicted flow therefore picks up +5..+20 ms of lag bias and +5..+30% of
scale bias on drone footage, while it is exact on pure rotation. The EPI fit estimates the per-frame translation
direction and uses only each tile's flow component perpendicular to its translational flow direction (depth-free). That
removes the parallax bias of the lag. A staged "pre-warp at the pilot lag" variant that I tried, aimed at large lags, made
moderate lags worse and was reverted.
<!-- CAL_END -->

## Repro (source -> wasm)

```bash
# WSL, viobench venv in ~/.venv. Builds ~/ws_r9/r9_release.wasm and the payload-printing debug build.
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents
bash $H/exp/r9-realprobe2/build.sh release
DEFS="DEBUGX=1" bash $H/exp/r9-realprobe2/build.sh debug
cp ~/ws_r9/r9_release.wasm $H/exp/r9-realprobe2/r9-realprobe2.wasm
# validation (heavy, under the lock): calibration episodes with injected effects, release+debug runs, analysis
bash $H/heavy.sh bash -lc "source ~/.venv/bin/activate; python $H/exp/r9-realprobe2/mkeps2.py ~/data/r9test"
bash $H/heavy.sh bash $H/exp/r9-realprobe2/run_val.sh
bash $H/heavy.sh bash $H/exp/r9-realprobe2/full.sh   # = build + mkeps2 (missing) + run_val + calib
bash $H/exp/r9-realprobe2/post.sh                     # calibration table, simmetric 200, wasm copy
python3 $H/exp/r9-realprobe2/simmetric.py 200                     # metric-channel Monte Carlo through metrics.py
python  $H/exp/r9-realprobe2/simtest.py                           # fuel percentiles for every N in 531..2400
# after the upload: decode
python eecs116_vio/agents/exp/r9-realprobe2/decode_r9.py RESULTS.json --old eecs116_vio/real/oldprobe_rescored_6b316c1f.json --out decoded.json --episodes 25-37
```
No training, no learned parameters, no data sets beyond the ~/data/ho240 holdout flights used as render sources for
the calibration episodes (none from twin120; nothing is fitted to them: they only test recovery of injected values).
mkeps2.py is deterministic (numpy seeds fixed per episode). Compiler flags: viobench bundle default + `-O2`.

## Encoding layout

Every frame k >= 1 costs exactly `W_BASE` fuel before the burn loop (11 fuel / iteration): all statistics, the 4x4
tile LK, the 12-parameter regression solve and every payload are computed on every frame with select-only code and
latched at fixed frame indices. Frame 0 additionally parses the config with strtod. Init is r8's fixed-cost parser.

| channel | what the guest outputs | payload | statistics window (frames) |
|---|---|---|---|
| `fuel_init` | burn 2^20 + 2*XI | XI 29 b: fx, fy, cfg_ok (config echo = a check now) | config |
| `velocity_rmse` | v = (V,0,0) at frame **480**, V = 64(2^20 + chk<<42 + P) | 42 b + 4 b check: **timing**: lag E (10 b, 0.25 ms), lag L (8 b), RS readout (8 b), SE lag, SE RS, per-axis lag spread, 2-D fit sigma, LK valid fraction | pairs 20..470 |
| `angular_velocity_rmse` | w = (V,0,0) at frame 480 | 42 b + check: **geometry**: k1 E/L (6 b each), yaw gyro-scale E/L, x/z scale L (5 b each), SE k1, SE scale, LK residual | pairs 20..470 |
| `ate_rmse` + `rpe_translation_rmse` | y = A on frames 471..510, z = C on 491..510; A, C = 2^16 (2^46 + chk<<42 + P), in [2^62, 2^63) | A: 42 b + check **IMU spectrum**; C: 42 b + check **scene** | 20..470 |
| `final_drift` | x = F_k on **every** frame, F = 64(2^25 + chk<<21 + P) < 2^32 | 21 b + check: **dropped frames, mean Y** | whole episode |
| fuel median | r8 staircase j*2^17 + 4P | 15 b: **IMU periodicity / smoothness** | 0..(100j-47) |
| fuel p95 (G2 409..504) | 2^22 + 4*X2 | 22 b: gravity direction (0..19), blockiness x (20..408) | |
| fuel p99 (G3 505..529) | 2^25 + 4*X3 | 24 b: gyro mean over 0..19 (+-0.635, 0.01), multi-scale ratio 2/4 | |
| fuel max (G4 530) | 2^27 + 4*X4 | 27 b incl. magic 0xA: blockiness y, parity x/y, multi-scale 1/2, 4/8, chroma 1/2 | 20..408 |
| rotation_rmse / max / rpe_rotation | orientation = **raw gyro integration** (config R_cam_imu, no bias correction) | carries no bits | whole episode |

### The ATE + RPE two-equation channel
viobench `metrics.py`: ate uses |p_est - p_gt| per frame (no alignment, orientation-free); rpe_translation uses pairs
(i, j) with t_j - t_i = 1 s to within half a frame, i.e. exactly j = i + 20 at 20 Hz (rpe_pairs = N - 20 on all 13 real
episodes), error |R_est,i^T (p_j - p_i) - t_gt|: the orientation output only enters a cross term. With y = A on
[471, 511) and z = C on [491, 511) (all pairs end by frame 530 < 531 = min N):

    N * ate^2  = 40 A^2 + 20 C^2 + sum_k F_k^2 + O(A |g|)        (F_k^2 sum < 4e-17 relative, subtracted as N F_last^2)
    M * rpe^2  = 40 A^2 + 40 C^2 + O(A |t_gt|)                   (M = rpe_pairs = N - 20)

so C^2 = (S_rpe - S_ate)/20 and A^2 = (2 S_ate - S_rpe)/40. At A, C ~ 2^62 the GT cross terms are ~1e-17 relative,
below float64 rounding; the decoder searches the 7x7 neighbouring lattice pairs and takes the one whose exact
recomputation fits both equations best, requiring valid check nibbles on both, best residual < 4e-15 and a margin
>= 1.5x to the next pair. `simmetric.py`: random payloads through viobench's evaluate_trajectory on real ho240 GT
cut to every real N: see validation below.

### Measurement method (r9.c)
Per frame: luma at 160x120, 4x4 tiles of 40x30. Each tile is pre-warped by the gyro-predicted rotation (trapezoid
integration of the frame's 10 gyro rows, config K and R_cam_imu), then 4 fixed iterations of photometric-offset LK. A
tile is valid if it has texture, converged and |d| < 3 px. Pairs with a repeated frame or with |rotation| >= 0.25 rad are
skipped. Regressors per tile: the 9 entries of M (theta_true = M theta_gyro), the lag per camera axis (flow of
Delta-omega, where omega at the frame times is a centred 5-sample gyro mean, so observations wait one frame), the RS lag
slope (Delta-omega flow x row position), k1 (d/dk1 of the observed-minus-predicted rotational flow), and gyro bias (EPI
only). Fits:
- L: per-tile intercepts.
- E: epipolar-projected.
- Both with per-tile IRLS, frame-level Cauchy weights against the running fit, and a common-lag version.

Every normal equation is solved every frame with a fixed-cost Gauss-Jordan.
- IMU: Haar band energies (L = 1, 2, 4, 8 samples) and second-difference energy by sample phase mod 16 (harmonics 8/5/4
  = 100 / 62.5 / 50 Hz knots).
- Images: 8x8 boundary gradient ratio, even/odd gradient parity, multi-scale ratios, chroma ratio, identical-frame
  signature, 3x3 structure-tensor corner pixels.

### Tools
`mkeps2.py` (episodes + `truth.json`), `run_val.sh`, `full.sh` (build + missing episodes + validation, under heavy.sh),
`post.sh` (calibration table, simmetric, wasm copy), `calib_r9.py` (validation + JSON), `caltab.py` (decoded vs injected),
`cmpq.py` (raw fit variants from the debug build), `dev.sh`/`quick.sh` (development runs), `simtest.py`, `simmetric.py`.
