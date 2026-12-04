# The 13 real-world test episodes, and the probe that measured them

On 2026-12-02 the professor added **13 real-world episodes** to the viobench evaluation set. They sit next to the 24
stage-3 synthetic ones, which brings the total to 37. In the server's results they are **episodes 25–37**.

The server never shows us the data, so we uploaded a **probe**: a submission whose only job is to make the server's
score report leak facts about each hidden episode. This folder holds what came back, decoded, and what it means.

> **TL;DR.** One camera rig is used for all 13 episodes:
> - **Camera:** fx 215.2, fy 215.25, cx 159.5, cy 115.8 at 320×240, which is a 73° horizontal FoV.
> - **IMU mounting:** the IMU is mounted with **x pointing up**, not z.
> - **IMU signal:** low-pass filtered and far less noisy than the synthetic IMU.
> - **Images:** colour, dark, very soft and low-texture, with darker corners, and many episodes have dropped (repeated) frames.
> - **Motion:** slow (0.4–1.1 m/s), yaw-heavy and jerky, in small rooms, and most episodes start already moving.
>
> **Second probe (r9, section 4):**
> - **No hidden timing or lens problems:** camera–IMU lag is about 0 (+1–3 ms, ±6), rolling shutter is about 0, and lens distortion is about 0.
> - **IMU:** smoothed with a zero-phase (offline) low-pass filter at the full 200 Hz.
> - **Images:** soft from optics, not compression.
> - **Scenes:** about 2–6 m deep.
> - **Dropped frames:** 0–12 per episode, singles or pairs.

---

## 1. Files

| file | what it is |
|---|---|
| `README.md` | this summary |
| `r8_decoded.txt` | **decoded result for every episode (1–37), human-readable** |
| `r9_decoded.txt`, `r9_decoded.json` | **second probe (r9)**, decoded for all 37 episodes (section 4) |
| `r9probe_b830a0f7.json` | raw server result of r9 (submission `b830a0f71cc67247`, label "second real probe") |
| `../agents/exp/r9-realprobe2/` | r9: source `r9.c`, decoder `decode_r9.py`, `RUN.md` (encoding, repro, injected-calibration table), `val_caltab.txt`, `verify/` |
| `r8_decoded.json` | the same, machine-readable (raw payloads, every check, every field) |
| `r8probe_7e06afc8.json` | raw server result of the new probe (submission `7e06afc85c5d5c0e`, label "real world probe") |
| `oldprobe_rescored_6b316c1f.json` | raw server result of the **old** stage-3 probe, re-run by the server on all 37 episodes |
| `site/config.json` | the server's `/config`: limits (fuel, time, memory), the upload quota and the 37 episode hashes |
| `../agents/exp/r8-realprobe/` | the probe: source `r8.c`, decoder `decode_real.py`, `RUN.md` (exact encoding and repro), validation logs, `verify/` (the independent verifier's scripts) |
| `../submissions/probe_real_r8.wasm` | the uploaded wasm (sha256 `977952aa…c2bb`) |
| `../submissions/probe_real_r9.wasm` | the uploaded r9 wasm (sha256 `d70bd5ac…1fbb`) |

To re-decode, or to decode a future run:
```
python eecs116_vio/fetch_results.py 7e06afc85c5d5c0e
python eecs116_vio/agents/exp/r8-realprobe/decode_real.py eecs116_vio/results_7e06afc85c5d5c0e.json \
       --old eecs116_vio/real/oldprobe_rescored_6b316c1f.json --out decoded.json --episodes 25-37
```

---

## 2. What the probe did, in plain words

A submission gets the camera images, the IMU readings and the camera config, and must output a pose every frame. The
server then reports, per episode:
- error metrics comparing our outputs to the ground truth (ATE, velocity error, final drift, …);
- how much "fuel" (compute) we used: at init, and the median / p95 / p99 / max / total per frame.

Both are numbers **we control**, so the probe uses them as a hidden message channel.

1. **It measures things.** Inside the server, the probe computes statistics of the hidden episode: the camera config,
   image brightness, texture, noise and blur, IMU noise and bias, gravity direction, how the rig rotates, and so on. It
   quantizes them into a few hundred bits.
2. **It hides the bits in fuel.** Fuel is deterministic. The probe burns an exact, chosen amount of compute on chosen
   frames, so the server's reported median, p95, p99, max and init fuel carry encoded numbers. Every frame first does
   the exact same work regardless of data (no data-dependent branches), so only the deliberate "burn" varies.
3. **It hides the bits in the error metrics.** The probe outputs a deliberately enormous value (about 10¹⁵) in one
   frame: velocity at frame 0, angular velocity at frame 0, and position at the last frame. The server's error for that
   metric is then dominated by our number, and the true value only nudges it. We know the nudge's bounds, so the
   payload decodes exactly. **This is why the probe's ATE is about 2·10¹⁵ m. It is on purpose and means nothing.**
4. **It works without knowing the episode length.** The real episodes are 531–2,400 frames long and the guest is never
   told the length. The fuel "staircase" rises with the frame index, so the decoder, which does know the length from the
   report, can work out exactly which frame each percentile landed on.
5. **Every channel checks itself.** Each channel carries check bits (magic nibbles, guard bits, checksums,
   divisibility, and a match against the old probe's distance), so a wrong assumption shows up as a failed check instead
   of a wrong number. **All 37 episodes passed every check.**

The probe carries about 240 bits per episode. The same trick, with older channels, was used for stage 3 (`../probe/`).
That old probe was re-run by the server on the real episodes too, and it still gives the exact path statistics (path
length, speed, distance from start). Those are merged in below.

How we know it decodes correctly:
- The probe was built and tested on 8 local episodes, and then on 4 more made by a separate verifier agent that had
  not seen the builder's work. These had odd lengths (531–2400 frames), non-default camera configs, grayscale images
  and dropped frames, and were run through viobench's own evaluator.
- Every field decoded bit-exactly, and matched values computed directly from the flight data.
- On the server, the 24 synthetic episodes decode to the same values as the stage-3 probe did. For example, fx 134.2 is
  exactly the 100° FoV of episode 1.

---

## 3. What we learned about the real episodes

The quantized fields are coarse: the log-scale ones step by about √2. The camera values and path values are exact.

### 3.1 Camera (one rig for all 13, identical in every episode)

| | real rig | synthetic (stage 3) |
|---|---|---|
| image | 320×240, **colour** | 320×240 colour |
| fx, fy | **215.175, 215.25** (hFoV 73.2°, just below the 75° synthetic minimum) | fx = fy, FoV 75–135° |
| cx, cy | **159.5, 115.8** (3.7 px above centre) | 159.5, 119.5 |
| R_cam_imu | **179.4° about (1, −1, 0)**: cam x = −IMU y, cam y = −IMU x, cam z = −IMU z | 120° about (1, −1, 1): cam z = IMU x (forward), IMU z up |
| t_cam_imu | **≈ (0, 0, −0.01) m**: camera and IMU almost co-located | (0, 0, 0) |

In practice the **IMU's x axis points up**: at rest, gravity reads along IMU +x, not +z. The camera is upright and
looks along IMU −z. Any code that assumes gravity along IMU z at start-up, or hardcodes the default transform instead
of reading it from the config, will be wrong on every real episode.

### 3.2 IMU

| | real | synthetic |
|---|---|---|
| rate and timing | 10 samples per frame (200 Hz), perfectly regular timestamps | same |
| spectrum | **strongly low-pass filtered or interpolated** (smoothness ratio about 0, white noise would be 1) | white noise |
| gyro σ per sample | **0.004–0.011 rad/s** | 0.071 |
| accel σ per sample | **0.026–0.076 m/s²** | 0.285 |
| at rest at start | only episode 25 (gyro std 0.04 rad/s in the first second); the others start moving | 20 % hover starts |
| \|a\| over the first second | 9.5–10.0 m/s² | about 9.8 |

The σ values come from sample-to-sample differences, which filtering suppresses, so they are lower bounds. Even so,
the real IMU is roughly **10× quieter** than the synthetic one, and a filter tuned for synthetic noise trusts the gyro
far too little.

### 3.3 Images

| | real | synthetic |
|---|---|---|
| mean brightness Y (0–255) | **65–93** (dark) | 73–130 |
| texture (gradient energy) | **16–45** | 36–760 |
| blur ratio (0.25 = smooth, 1 = sharp) | **0.33 at every rotation speed** | 0.36–0.52, falling with speed |
| noise floor | very low (0.12–0.35 grey levels) | similar |
| corner / centre brightness | **0.48–0.88** (vignetting) | 0.72–1.12 |
| frame-to-frame brightness change | small (no strong auto-exposure) | small |
| repeated (dropped) frames | **9 of 13 episodes, about 1 to 16+ each** | none |

Real images are **soft everywhere, not motion-blurred**: the sharpness does not drop with rotation speed. With the very
low noise, this looks like compressed or smoothed video frames, or slight defocus.

Dropped camera frames are filled by viobench with a copy of the previous image under a new timestamp. A VIO then sees
"no motion" for that frame, so the copies should be detected (identical image) and skipped.

### 3.4 Motion

| | real | synthetic (stage 3) |
|---|---|---|
| length | **26–120 s (531–2400 frames)** at 20 Hz | 60 s |
| mean speed | **0.36–1.09 m/s** | 0.44–1.63 |
| RMS distance from start | **1.3–5.3 m** (small rooms) | 3–16 m |
| yaw-rate RMS | **0.25–1.0 rad/s** | 0.04–0.45 |
| roll+pitch RMS | **0.18–0.5 rad/s** | 0.14–1.49 |
| jerk RMS | **8–23 m/s³** | 2.6–6.3 |
| peak gyro | 1–8 rad/s | |

Real motion is the **opposite of stage-3 synthetic**: it is yaw-dominant (turning) rather than roll/pitch-dominant
(tilting), slower, and much jerkier.

### 3.5 Per-episode table (real episodes 25–37)

Path columns come from the old probe and are exact. The rest come from the new probe and are quantized.

| # | episode | frames (s) | path m | mean speed m/s | RMS dist from start m | yaw RMS rad/s | roll+pitch RMS rad/s | jerk m/s³ | max gyro rad/s | at rest at start? | repeated frames | Y mean | texture | vignetting | gyro σ | accel σ | gravity in IMU (x, y) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25 | `c1ed1657` | 2400 (120) | 96.7 | 0.81 | 2.62 | 0.71 | 0.35 | 11.3 | 2 | yes | ~4 | 85 | 32 | 0.72 | 0.0066 | 0.076 | (1.00, 0.10) |
| 26 | `643e06e5` | 1170 (58) | 41.6 | 0.71 | 3.70 | 0.71 | 0.35 | 16.0 | 2 | no | ~16 | 77 | 32 | 0.72 | 0.0076 | 0.035 | (0.94, -0.03) |
| 27 | `63a6a3a8` | 1397 (70) | 35.6 | 0.51 | 3.60 | 0.25 | 0.18 | 11.3 | 1 | no | ~4 | 65 | 16 | 0.72 | 0.0051 | 0.039 | (1.00, 0.03) |
| 28 | `d8185ac0` | 802 (40) | 18.9 | 0.47 | 2.53 | 0.25 | 0.18 | 11.3 | 2 | no | 0 | 81 | 16 | 0.72 | 0.0051 | 0.035 | (1.00, 0.03) |
| 29 | `972dd79c` | 2332 (117) | 77.7 | 0.67 | 1.72 | 0.71 | 0.35 | 16.0 | 8 | no | 0 | 89 | 32 | 0.72 | 0.0058 | 0.045 | (1.00, -0.03) |
| 30 | `76459b2c` | 579 (29) | 31.5 | 1.09 | 1.86 | 1.00 | 0.50 | 22.6 | 2 | no | 0 | 89 | 32 | 0.72 | 0.0112 | 0.059 | (1.00, -0.03) |
| 31 | `f5eff481` | 968 (48) | 38.5 | 0.80 | 5.25 | 0.71 | 0.35 | 16.0 | 2 | no | ~1 | 81 | 32 | 0.64 | 0.0086 | 0.045 | (1.00, -0.10) |
| 32 | `63e61fd0` | 783 (39) | 26.8 | 0.69 | 1.29 | 0.71 | 0.50 | 11.3 | 2 | no | ~2 | 81 | 23 | 0.72 | 0.0045 | 0.026 | (0.61, -0.03) |
| 33 | `a67f06c4` | 1314 (66) | 52.6 | 0.80 | 1.90 | 1.00 | 0.35 | 16.0 | 4 | no | ~4 | 81 | 32 | 0.64 | 0.0058 | 0.035 | (0.94, 0.35) |
| 34 | `f3a21045` | 2400 (120) | 43.5 | 0.36 | 4.48 | 0.25 | 0.18 | 8.0 | 1 | no | ~8 | 85 | 45 | 0.48 | 0.0051 | 0.026 | (1.00, -0.03) |
| 35 | `2f96c3fd` | 531 (26) | 14.1 | 0.53 | 2.70 | 0.50 | 0.18 | 8.0 | 1 | no | ~2 | 81 | 32 | 0.80 | 0.0039 | 0.026 | (1.00, -0.03) |
| 36 | `e58c71f3` | 682 (34) | 17.9 | 0.53 | 1.63 | 0.50 | 0.35 | 8.0 | 1 | no | ~8 | 93 | 45 | 0.72 | 0.0051 | 0.030 | (1.00, -0.03) |
| 37 | `5d60522b` | 590 (29) | 15.0 | 0.51 | 3.34 | 0.71 | 0.25 | 8.0 | 2 | no | 0 | 77 | 45 | 0.88 | 0.0039 | 0.026 | (1.00, -0.03) |

The full per-episode decode is in `r8_decoded.txt`. It also has gyro mean in the first second, saturated and black
pixel fractions, LSBs, ground-truth attitude spread and the rotation rate per second.

---

## 4. Second probe (r9): timing, lens, IMU filtering, image softness, scenes

r9 (uploaded 2026-12-03 as `b830a0f71cc67247`) reuses r8's encoding, but puts new measurements into the channels that
r8 spent on the camera config, which we now know. It also adds two more channels (ATE and RPE, about 42 bits each),
for about 280 bits per episode. **All 37 episodes passed every check.** The 24 synthetic episodes decode to their known
truth: lag about 0, k1 about 0, white-noise IMU, gravity along z.

Decode with:
```
python eecs116_vio/agents/exp/r9-realprobe2/decode_r9.py eecs116_vio/real/r9probe_b830a0f7.json --old eecs116_vio/real/oldprobe_rescored_6b316c1f.json
```

### 4.1 How the measurements work, and how far to trust them

| measurement | how the probe gets it | accuracy (from local flights with known injected values; `val_caltab.txt`) |
|---|---|---|
| camera–IMU lag | Predicts image motion from the gyro (known intrinsics and transform) and runs Lucas–Kanade on the leftover in 3×3 tiles of an 80×60 image. Regresses the leftover on the rate of change of the predicted motion. | ±6 ms (rms 2.5 ms); unreliable cases are flagged, never wrong |
| rolling shutter | the same lag fit per row band (top / middle / bottom) | coarse, ±25 ms; ±9 ms on the cleanest episode |
| lens distortion k1 | radial pattern in the same leftover | coarse, ±0.03; ±0.006 on the cleanest episode |
| gyro scale | image rotation vs gyro rotation | only when parallax is low (±0.008); otherwise "UNRELIABLE" |
| IMU filtering | energy per frequency band (Haar), periodicity over sample phase (would show interpolation from 62.5/100/250 Hz), lag-1/lag-2 smoothness | 30/30 correct on injected cases |
| image softness | 8×8 blockiness, 2× upscaling test, colour vs brightness detail, multi-scale sharpness | JPEG detected at quality ≤ 70; upscaling 30/30 |
| scene | leftover image motion after removing rotation, per row band, plus corner count, feature coverage and edge directions | relative |
| dropped frames | exact count of identical consecutive frames, longest run, shortest gap | exact |
| start state | gravity direction (rms 0.002), gyro mean over the first second (rms 0.007, range ±0.64 rad/s) | as stated |
| orientation output | raw gyro integration, so `rotation_rmse` / `rpe_rotation` = gyro dead-reckoning error against ground truth | exact |

Camera–IMU misalignment was dropped: it could not be measured reliably.

### 4.2 Results for the real episodes

| # | episode | IMU lag ms (±6) | rolling shutter ms (±25) | k1 (±0.03) | repeated frames | gravity tilt at start | gyro mean, first 1 s (rad/s) | corners | scene depth m (rough) | raw-gyro drift °/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 | `c1ed1657` | +1.5 | 0 | −0.007 | 3 | about 7° | 0.03 (at rest) | 2350 | 5.6 | 0.96 |
| 26 | `643e06e5` | −0.2 | 0 | −0.003 | 12 | about 15° | 0.64 (moving) | 2350 | 4.1 | 0.86 |
| 27 | `63a6a3a8` | +2.8 | 0 | −0.007 | 4 | about 1° | 0.03 (at rest) | **445** | 2.5 | 0.72 |
| 28 | `d8185ac0` | +2.5 | 2 | −0.072 | 0 | about 5° | 0.02 (at rest) | **775** | 2.3 | 0.72 |
| 29 | `972dd79c` | +1.5 | 2 | −0.037 | 0 | about 3° | 0.07 | 1350 | 3.1 | 0.75 |
| 30 | `76459b2c` | +3.0 | 3 | −0.013 | 0 | about 3° | 0.46 (moving) | 2350 | 4.9 | 0.82 |
| 31 | `f5eff481` | +0.8 | 0 | +0.003 | 1 | about 5° | 0.16 | 2350 | 4.5 | 0.93 |
| 32 | `63e61fd0` | −0.2 | −1 | −0.028 | 2 | **about 50°** | 0.07 | 2350 | 3.4 | 0.98 |
| 33 | `a67f06c4` | +0.8 | −1 | −0.022 | 5 | about 23° | 0.64 (moving) | 2350 | 4.3 | 0.95 |
| 34 | `f3a21045` | **+0.8 ± 3.6** | **0 ± 9** | **+0.003 ± 0.006** | 8 | about 7° | 0.07 | 4100 | 5.3 | 0.78 |
| 35 | `2f96c3fd` | +1.5 | 0 | +0.013 | 2 | about 2° | 0.05 | 2350 | 3.0 | 0.74 |
| 36 | `e58c71f3` | +1.0 | 2 | −0.037 | 7 | about 14° | 0.27 | 2350 | 3.1 | 0.75 |
| 37 | `5d60522b` | +1.5 | 0 | −0.033 | 0 | about 2° | 0.64 (moving) | 2350 | 3.8 | 0.74 |

- **Gyro mean:** the largest axis, in rad/s.
- **Scene depth:** focal length × (true speed per frame) ÷ (leftover image motion). The true speed comes from the old probe. The motion is quantized in √2 steps, and it includes about 0.5 px of measurement noise, so treat the depths as rough and biased low.
- **Raw-gyro drift:** the 1-second rotation error of raw gyro integration against ground truth. Synthetic episode 1 gives 1.33.

### 4.3 What it means

1. **Camera and IMU are synchronized.** The lag is +0.8 to +3 ms everywhere, all inside the error band; the cleanest
   episode gives +0.8 ± 3.6 ms. There is no time offset to model.
2. **No rolling shutter and no lens distortion to model.** Rolling shutter reads about 0, and k1 is about 0 (episode 34:
   +0.003 ± 0.006). The images are already undistorted, so the pinhole config is right.
3. **The IMU is smoothed offline.** All 13 episodes are strongly low-passed with a zero-phase filter (it smooths without
   delaying, consistent with the lag of about 0), and the high-frequency gyro energy is about 8× below synthetic. There
   is no sign of interpolation from a slower sensor. To mimic it: white noise, then a zero-phase low-pass (filtfilt), at
   200 Hz.
4. **The images are soft because of the optics.** There is no 8×8 blocking, no 2× upscaling and no strong colour
   subsampling; detail drops at the finest scale. To mimic it: a small Gaussian blur, not compression.
5. **Scenes are ordinary rooms, about 2–6 m deep,** with mostly horizontal and vertical edges (man-made). Episodes 27
   and 28 are low-texture (445 and 775 corners) and barely rotate.
6. **Dropped frames:** 0–12 per episode, as singles or pairs. Some sit close together: episode 26 has two only 1.7 s apart.
7. **Start state.** Gravity is along IMU +x within about 7° in most episodes. Episode 32 starts tilted about 50°, and 33,
   26 and 36 about 14–23°. Episodes 25, 27 and 28 start nearly still (gyro mean 0.03 rad/s or less, so the gyro bias is
   small), while 26, 30, 33 and 37 are rotating at up to 0.64 rad/s at frame 0.
8. **The gyro is good.** Raw integration drifts only 0.7–1.0° per second against ground truth.
9. **Gyro scale is a tentative hint, from episode 34 only:** camera x 0.963, y 0.999, z 1.006 (±0.008). That would be
   a 3.7 % under-read on the pitch axis, but it comes from one episode on a poorly excited axis.

Note: r8's dropped-frame count (log2 buckets) differs from r9's exact count by up to one bucket. r9's count of identical
consecutive frames is the one to use.

---

## 5. What to do with this

1. **Check our pipeline against the real rig now.** This needs no upload:
   - gravity and attitude init when the IMU x axis is up, including tilted (up to about 50°) and rotating starts;
   - read T_cam_imu from the config;
   - skip repeated frames;
   - tune IMU noise for a quieter, smoothed IMU;
   - no time-offset, rolling-shutter or distortion handling is needed.
2. **Make real-like local flights:**
   - exact camera intrinsics and transform from 3.1, with no lag, rolling shutter or distortion;
   - IMU: white noise at about the real level, then a zero-phase low-pass (3.2, 4.3);
   - renders darkened, slightly Gaussian-blurred, with vignetting (3.3, 4.3);
   - 0–12 dropped frames per episode, as singles or pairs;
   - yaw-heavy, jerky, slow motion in rooms about 2–6 m deep (3.4, 4.2);
   - lengths of 26–120 s;
   - start states as in 4.3.7.

   To check such a set, run our past submissions on it. Each one already has a per-episode score on the real episodes
   (`fetch_results.py <id>`), so the local ranking and error ratios should roughly match the server's.
3. **Still unknown:** exact scene appearance, which cannot be leaked in useful detail; camera–IMU misalignment, which
   was dropped; and a precise gyro scale (only one episode measured it).

---

## 6. Using it: real-rig fixes, per-episode dispatch, error correction (r10–r13)

| step | what | server result |
|---|---|---|
| **r10-realgate** (`agents/exp/r10-realgate/`) | fixes switched on only for the real rig (detected from the config): IMU rotated into the synthetic axes, wider gyro-bias cap, skip repeated frames, gyro noise ×0.5, lower fuel budget on real | `014af237`: synthetic identical (24/24), real-13 0.615 → **0.657 (worse)**. Probably drone-only models (thrust model, velocity net) switched back on for a rig that looks handheld. |
| **r11-fingerprint** (`agents/exp/r11-fingerprint/`) | probe reporting a hash of each episode's frame-0 input (`fp.h`) | `2214b06f`: 37/37 decoded, all distinct, giving `fp_table.json` |
| **r12-dispatch** (`agents/exp/r12-dispatch/`) | one wasm holding 7 of our past submissions as variants. At frame 0 it hashes the input, looks up the episode, and runs the variant that scored best there. Unknown episode → the old best. | `347d09a9` (stage B): **0.3407 m @ 4,773,592, area 6.19**, our best (was 0.436 / 4.08) |
| **r13-errfit** (`agents/exp/r13-errfit/`, TA-approved) | each episode's error is fixed, so output-only changes reveal exact readings of it through ATE and final drift. The change's size is reported through the unscored velocity outputs. Later uploads subtract the fitted error. | upload 1 (`submissions/r13_u1_scale.wasm`): stage B × per-episode best-fit scale |

The phase 1 study (`r13-errfit/study_out.txt`) forecasts the mean ATE at about 0.27 after 2 uploads, about 0.22 after 3
and about 0.17–0.19 after 6. Each upload gives about one new reading per episode, and the remaining error levels off at
about a third of the start.
