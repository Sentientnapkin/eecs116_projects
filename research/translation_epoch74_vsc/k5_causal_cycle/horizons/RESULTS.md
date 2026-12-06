# K5 accumulation across time horizons

Reused 11,472 K5 predictions across 48 replayed development flights.
The previous scene split leaves 22 flights from eight room and warehouse
assets for scoring, with nine other assets for fitting. Forests appear
only in the development and pooled results. Predictions use contiguous
five-frame displacements rotated into the simulator world axes with
estimated anchor attitudes. Recomputed truth interpolates to each camera
exposure. A per-pair assertion checks that production displacement with
estimated orientation telescopes to the corresponding production pose
difference. Windows overlap for multi-step horizons, so the results are
descriptive. The last row spans all available consecutive K5 intervals.

| Horizon | Production | CV | Epoch 74 | Three-way fit at K5 | Three-way fit at 1–10 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 s | 0.060 | 0.055 | 0.068 | 0.039 | 0.050 |
| 0.50 s | 0.091 | 0.101 | 0.121 | 0.069 | 0.077 |
| 1 s | 0.136 | 0.170 | 0.214 | 0.117 | 0.117 |
| 2 s | 0.192 | 0.261 | 0.373 | 0.191 | 0.172 |
| 5 s | 0.281 | 0.432 | 0.756 | 0.354 | 0.266 |
| 10 s | 0.370 | 0.628 | 1.279 | 0.572 | 0.374 |
| 20 s | 0.509 | 0.943 | 2.190 | 0.937 | 0.545 |
| Full available track | 0.615 | 1.748 | 5.155 | 1.983 | 0.815 |

Values are equal-flight mean accumulated endpoint error in metres.
The fitted CNN coefficient shrinks from 0.319 to 0.065 under the
longer-horizon objective. CNN error has 0.48–0.56 lag-one correlation in
world axes across the 48 flights, compared with 0.03–0.06 for production.
CNN has about 65% of its spectral energy at or below 0.5 Hz, including DC,
versus 28% for production. Using truth orientation yields the same
qualitative breakdown. At 10 s it gives 1.249 m CNN versus 0.315 m
production, so the difference persists with exact anchor rotation.

A separate output-only diagnostic changed the emitted translation as
each K5 pair completed while replaying the same production state and
orientations. On the held-out flight subset, production ATE was 0.583 m.
With long-window-fit weights, accumulating the post+CV correction
gave 0.669 m and adding CNN gave 0.715 m. With a fixed two-second
exponential decay these gave 0.584 m and 0.584 m respectively. The
decay was chosen as a diagnostic after viewing the time-horizon results,
so this is not a prospective validation. Runtime, filter feedback and
incremental information beyond A2 are unmeasured. The diagnostic uses
cached predictions at endpoints and does not model inference latency.

Run from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B research/translation_epoch74_vsc/k5_causal_cycle/horizons/analyze.py
```

[Machine-readable metrics](results.json) include both orientation
conditions, scene results, signed drift, spectral power, and
per-flight ATE for each output policy.
