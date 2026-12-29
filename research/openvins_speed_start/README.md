# Does a speed from a network help OpenVINS start in mid-flight?

## Plan (written before any run on the held-out flights)

**Question.** OpenVINS starts in mid-flight from a short window of images and IMU. Does telling that start the drone's speed help,
and is the speed of our 67,604-parameter CNN good enough to do so?

**Versions.** Same tracker, same filter, same refinement; only the start is told something different.

| | version | what the start is told |
|---|---|---|
| 1 | `own` | nothing (OpenVINS's own dynamic start) |
| 2 | `zero` | "speed is 0, give or take 1 m/s per axis" |
| 3 | `cnn` | the CNN's speed with its own uncertainty |
| 4 | `noisy` | the true speed plus 0.3 m/s random error per axis, with sigma 0.3 |
| 5 | `exact` | the true speed, sigma 0.02 (upper limit, not a method) |
| 6 | `depth` | MiDaS v2.1 small depth of the first image, with RANSAC (Merrill et al., RSS 2023) |

The speed (2 to 5) belongs to the newest image of the window. It enters both steps of the start: three extra rows in the closed-form
solution and one extra residual in the refinement. The depth (6) enters the closed-form solution only, as in the paper.

**Windows.** 0.3, 0.5, 1 and 2 s.

**Runs.** 20 starts per EuRoC flight, evenly spread over the times the drone flies faster than 0.5 m/s, 10 s each, 376x240, one camera.
Same starts as `--moving-starts 10` in VIO_research. Settings are chosen on MH_01, MH_05, V1_01, V1_03, V2_03 only; the other six
flights (120 starts) are run once, at the end.

**Score.** Failures count as failures. Main number: good runs (position error below 0.5 m over 10 s, and an estimate for at least half
of the images), compared start by start with version 1 (sign test). Also: speed error 0.3 to 2 s after the first image, time to a usable
speed (below 0.3 m/s for 0.5 s), runs off by more than 1 m/s.

**How to read it, fixed in advance.**
- `noisy` not clearly better than `own` and `zero` at 0.3 and 0.5 s: a network of today's accuracy is unlikely to help this start.
- only `exact` better: a much more accurate network would be needed.
- `cnn` close to `zero`: the CNN's information is not used, only the damping of a prior.
- The benefit should shrink as the window grows.

**Settings, chosen on the five tuning flights before the held-out run.** The same for all versions unless noted.

| setting | value | what the tuning flights said (good runs of 100, window 0.3 s / 0.5 s) |
|---|---|---|
| most refinement rounds | 300 (OpenVINS: 50) | `own` 65 / 69 against 59 / 70 with 50; no time limit, because computing time is not the question here |
| points needed for a start | 15 (setting 20) | `own` 65 / 67; 55 / 74 with 50; 65 / 69 with 75: no clear difference |
| trust in the start | the start's own covariance for speed and accelerometer bias | at 0.3 s `own` 79, against 65 with OpenVINS's factor of 100 and 75 with 10; `cnn` 75, 67, 78 |
| weight of the speed in the closed form | 1 | `cnn` 68 / 70, 67 / 71, 65 / 69 for 1, 10, 100; `zero` best with 1 |
| sigma of the speed | as given | `cnn` 67 / 71, and 53 / 68 with twice the sigma |
| depth: RANSAC | off | 68 / 75 without, 58 / 75 and 58 / 79 with (1 and 3 pixels). The paper uses it but gives no thresholds |

Changes to OpenVINS that apply to version 1 too: it is told that the drone is flying, so it does not look for a standstill; at least 3
sightings per point (it asks for none below 1 s); the closed form is computed in scaled units, because its rank test otherwise refuses
nearly every window of 0.3 s; and the estimate counts from the moment the start succeeds, not from the first camera update 0.25 s later.

**Added before the held-out run:** `noisy0.1` and `noisy0.2`, the true speed with 0.1 and 0.2 m/s error, to see how accurate a network
would have to be.

## Results (measured here, 120 starts on six held-out flights, run once)

Good runs of 120, 376x240 images:

| window | 1 own | 2 zero | 3 cnn | 4 noisy, 0.3 m/s | noisy, 0.2 | noisy, 0.1 | 5 exact | 6 depth |
|---|---|---|---|---|---|---|---|---|
| 0.3 s | 97 | 93 | 104 | 102 | 108 | 111 | 117 | 78 |
| 0.5 s | 106 | 110 | 115 | 109 | 112 | 115 | 118 | 83 |
| 1 s | 110 | 109 | 113 | 113 | | | 119 | 102 |
| 2 s | 113 | 110 | 112 | 113 | | | 118 | 95 |

Good runs of 120, 752x480 images (the CNN still sees its small ones):

| window | 1 own | 3 cnn | 4 noisy, 0.3 m/s | 5 exact | 6 depth |
|---|---|---|---|---|---|
| 0.3 s | 104 | 100 | 109 | 120 | 78 |
| 0.5 s | 103 | 109 | 113 | 119 | 96 |

Median speed error in the first estimate, m/s, 376x240: `own` 0.17 at 0.3 s and 0.14 at 0.5 s; `cnn` 0.27 and 0.22; `noisy` 0.22 and 0.16;
`exact` 0.00. All columns are in `results/heldout.md`, single runs in `results/*.json`.

**What it says**
- `exact` clearly wins at 0.3 and 0.5 s (p below 0.002 in all four comparisons). The way the speed is fed in works, and a good speed is worth having.
- `cnn` does not start sooner and its typical speed is worse than OpenVINS's own. It turned some bad starts into good ones on small
  images: at 0.3 and 0.5 s together 31 won and 15 lost against `own`. On full-size images that was gone: 25 won, 23 lost. Only one of
  its six comparisons with `own` is below p = 0.05 (0.5 s, small images, p = 0.035), which is what chance can give.
- `noisy` at 0.3 m/s is not clearly better than `own` or `zero` at 376x240. By the rule fixed above, a network of today's accuracy is
  unlikely to help this start much. (On full-size images it won at 0.5 s, p = 0.03, but not at 0.3 s.) With 0.1 m/s it was better (p = 0.007 and 0.02), with 0.2 m/s it was in between (p = 0.05 and 0.15).
- `depth` was worse than `own` everywhere. That is our own version of the paper's method, not the authors' code.

**Limits**
- The CNN is `A2_kd`, trained in simulation only, 0.31 to 0.45 m/s error per axis on EuRoC. The better `taught` weights were not at hand.
- EuRoC only, a benchmark that this project has used many times. The 0.3 and 0.5 s runs share their starts, so sums over both are not independent.
- `noisy` draws a new error for every image. A network's errors last longer, but one start uses one speed, so this hardly matters here.
- IMU biases are assumed zero for all versions, though EuRoC's gyroscope is off by about 0.08 rad/s.
- The depth version returns the true speed when the depth is perfect (`test_start.cpp`). With MiDaS's real depth it does not help here.
  The paper reports a gain with its own window handling, keyframes and RANSAC thresholds, which it does not give in full.
- Computing time was not compared.

## Repeat

EuRoC in `<vio_research>/bench/data`, OpenVINS 6948812 in `/opt/open_vins` (see VIO_research's Dockerfile), then

```bash
python3 patch_openvins.py /opt/open_vins   # then build and install OpenVINS
```

```bash
cmake -S . -B build -DVIO_RESEARCH=<vio_research> && cmake --build build && build/test_start
```

```bash
python3 prepare.py speeds <work> <vio_research> A2_kd.pt   # weights: velnet/import_weights.py on r13-errfit/src_t3/r10.c
```

```bash
python3 prepare.py depth <work> <vio_research> <work>/midas   # MiDaS v3_1 code there, midas_v21_small_256 as <work>/ext/midas_small.pt
```

```bash
python3 run.py <work> <vio_research> build/run_start --set held-out && python3 score.py <work> <vio_research> --set held-out
```

Python needs torch, opencv, pyyaml and geffnet. The tuning rows with weight 10 (`cnn` 75 and 78 with less inflation) used `--weight 10`.
