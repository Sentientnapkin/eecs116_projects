# Startup depth confirmation

The previously measured startup variant uses one log-depth row per feature,
standard deviation 0.30, and only images from the first two seconds. This
run freezes those settings and compares depth off, full CNN depth, exact
rendered depth on the same exposure schedule, and CNN depth pooled into
a 4×3 grid of regional medians. Coarse predictions come from the full CNN
for this test. Filter fuel excludes host inference and rendering.

The metadata-only draw uses a pinned hash ordering and one flight per
eligible asset before reusing assets. The 16 room flights use distinct
assets absent from training, checkpoint selection, and the preceding
24-flight depth experiment. Available Stage 3 VAL metadata yielded no
additional eligible warehouse or forest assets under those rules. The
eight new warehouse and eight new forest flights test new trajectories
from known assets and are reported separately. This is a local VAL study.
No hidden evaluator or final test split is used.

The worker saves only the first 41 depth frames per episode and scores the
full 1,200-frame trajectory. It overlaps one cache builder with one CPU
playback task on the shared workstation. Results and module/cache hashes
are saved per episode and in `asset_disjoint.json` and
`flight_disjoint_only.json`. The pooled summary combines distinct test
cohorts, so use the separate cohort reports for claims of generalization.

From the repository root:

```sh
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
depth_py=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
setsid timeout 75m "$depth_py" -u research/vsc_metric_depth/confirmation/run.py \
  > research/vsc_metric_depth/confirmation/run.log 2>&1 < /dev/null &
echo "$!" > research/vsc_metric_depth/confirmation/run.pid
```
