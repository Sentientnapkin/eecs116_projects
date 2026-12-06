# Matched 24-flight depth follow-up

The cohort is the available 8-room, 8-warehouse, 8-forest public VAL proxy
from `../baseline/pool`. The original 0.407 m journal panel is a separate
suite. The same sensor stream is played through six arms per flight.

- Off and the existing seed-only update.
- Exact rendered depth using the seed or a 0.10 log-depth standard deviation row.
- Real CNN depth using the seed or a depth row with either 0.10 or 0.30
  log-depth standard deviation.

The depth row records the log-depth residual between the provider and the
landmark linearization point before nullspace projection. These are attempted
rows, prior to innovation gating. They include triangulation and pose error,
and are distinct from the CNN's depth error against renderer truth. The
residual counters contribute a small amount of measured WASM fuel. Host
rendering, transfer, and CNN inference are outside measured guest step fuel.

Run from the project root using the workstation's existing environments.

```sh
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
depth_py=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
setsid timeout 80m "$depth_py" -u research/vsc_metric_depth/followup/run.py \
  > research/vsc_metric_depth/followup/run.log 2>&1 < /dev/null &
echo "$!" > research/vsc_metric_depth/followup/run.pid
```

The first three caches are reused for exact reproduction of the initial
screen. New CNN maps use FP32 GPU batching with cuDNN TF32 disabled. The
runner pipelines one cache builder with one playback loop and reuses results
with matching cache and module hashes. The cache adds approximately 2 GB
and references existing episode archives. The estimator never reads
ground-truth poses. The exact-depth diagnostic obtains rasterized Z at the
rendered exposure pose.

For a gravity-aligned error decomposition and checkpoint training-asset
overlap, run

```sh
"$depth_py" research/vsc_metric_depth/followup/diagnose.py
```

`summary.json` contains paired mean changes with episode bootstrap intervals,
scene means, and performance on the six hardest baseline flights. The
trajectory files and `diagnostics.json` support analysis of startup error
and vertical versus horizontal error. Gravity-aligned errors should be taken
from `diagnostics.json`, which rotates world up into the initial camera axes.

## Timing ablation

After the always-on arms showed forest regressions, the four-flight timing
screen compared first-2-second exposures with later exposures for seeding
and the 0.30 log-depth row. Clones retain the depth associated with their
original exposure. A track anchored before the cutoff can still be processed
after the cutoff. The startup row was expanded to the full proxy after that
screen, so this is exploratory and includes the selection flights.

```sh
"$depth_py" research/vsc_metric_depth/followup/timing_screen.py
"$depth_py" research/vsc_metric_depth/followup/timing_screen.py --full-startup-row
```

`timing_summary.json` and `timing24_summary.json` contain the paired runs.
`combined_summary.json` includes the scene means, paired intervals, and
the hardest-six subset for all arms. [RESULTS.md](RESULTS.md) summarizes the
comparison.
