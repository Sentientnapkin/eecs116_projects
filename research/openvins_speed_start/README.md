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
