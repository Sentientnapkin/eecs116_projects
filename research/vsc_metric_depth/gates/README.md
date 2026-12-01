# Causal startup depth gates

All variants use the existing 0.30 log-depth row. The earlier 24-flight
depth proxy is calibration. The separate 32-flight confirmation manifest is
evaluation. Only its 16 room flights are asset-disjoint from CNN training,
checkpoint selection, and the original depth proxy. It also has eight new
warehouse and eight new forest trajectories on known assets.

- **Warehouse image gate.** A ridge classifier uses 13 statistics from the
  first 80×60 RGB image. It is fitted to warehouse vs. other scene labels on
  the calibration flights.
- **Open-scene image gate.** The same classifier uses warehouse or forest
  vs. room labels. Both image gates use a fixed score threshold of zero.
  A gate either executes the original full startup schedule or leaves it
  disabled. The harness can score these choices using the corresponding
  complete trajectories.
- **Geometry gate.** An offline host prototype uses image tracks, integrated
  gyroscope rotation, and the displacement estimated by depth-off snace_vsc
  through frame 8. It requires at least 2.5 cm of estimated translation,
  rotation-compensated motion consistent with the estimated displacement,
  and an effective depth above 4 m. The 4 m threshold matches the baseline
  clone policy. Depth starts on frame 9, after all decision inputs have
  arrived, and ends at two seconds. The matched delayed-all control
  separates selectivity from starting later.

Scene labels are used for classifier training and evaluation only.
No test frame after the decision enters any gate input. No rendered depth,
CNN output or ground-truth pose enters the gate. For geometry, replay uses
the matching cached baseline states through frame 8, before depth can
influence either arm. The learned row uses cached host CNN depth at its
original exposure. Gate and CNN inference cost are outside measured fuel.

From the repository root:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
depth_py=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
setsid timeout 45m "$depth_py" -u research/vsc_metric_depth/gates/run.py \
  > research/vsc_metric_depth/gates/run.log 2>&1 < /dev/null &
echo "$!" > research/vsc_metric_depth/gates/run.pid
```

The runner waits for confirmation caches and trajectories if needed.
It records frozen coefficients in `frozen_gates.json`, decisions and
per-flight ATE in `confirmation_summary.json`, and leave-one-asset-out
calibration decisions in `dev_decisions.json`.
