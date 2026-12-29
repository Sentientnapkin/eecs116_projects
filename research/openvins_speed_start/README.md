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
