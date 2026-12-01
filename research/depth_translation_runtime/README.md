# Causal depth and bearing translation measurement

`runtime.py` provides a persistent, sensor-only relative translation producer. It loads the expanded checkpoint once by default; `stage='full'` selects the completed full-stage checkpoint path, or pass `checkpoint=...` for another compatible checkpoint. No GT, visibility masks, label paths or rendered depth are read. This is a standalone producer, not a filter integration.

```python
from runtime import DepthTranslationRuntime
runtime = DepthTranslationRuntime(stage='expanded')
measurement = runtime.push(timestamp_ns, gray, K, R_ref_body, Tbc)
```

Inputs:

- `timestamp_ns` is the exact integer exposure timestamp, in a common clock, strictly increasing. The caller supplies synchronization and the gyro-integrated orientation at that same exposure time; the runtime does not synchronize or integrate raw IMU samples.
- `gray` is native uint8 96×128; `K` is its 3×3 intrinsic matrix. The checkpoint was trained at this resolution.
- `R_ref_body` maps body vectors into any fixed reference orientation. It must be gyro-derived and consistent through a window. Relative body rotation is `R_ref_body_end.T @ R_ref_body_start`. It does not need a global heading.
- `Tbc` maps camera coordinates to body coordinates: its rotation is `R_body_camera`, its translation is the camera origin in body meters. Intrinsics and extrinsics must be fixed during each window.

`push` returns `None` while collecting a window. By default the first frame becomes an anchor and the first later frame at least 500 ms away closes it; that frame becomes the next anchor. Thus the output cadence follows input timestamps and may exceed 500 ms. A gap greater than 1 s returns an invalid `window_gap` record and starts a new anchor. Invalid arguments, duplicate and out-of-order timestamps raise `ValueError` without consuming the frame. `reset()` clears timing and anchor state. A closed window carries integer `start_timestamp_ns`, `end_timestamp_ns`, `dt_ns`, a Boolean `valid`, and `reason` (null on success). Solved windows additionally carry `frame='body_at_start'`, `displacement_body_start_m` (body-origin displacement in start-body axes), `lever_arm_change_body_start_m`, `checkpoint_sha256`, and geometric diagnostics. The sensor rotation computes the lever arm; no pose ground truth is involved. Failures can omit displacement and geometry fields. Consumers must check `valid` and field presence.

LK forward/backward filtering and finite/in-range inferred depth feed a bounded 180-iteration translation-only RANSAC and eight robust refit iterations. A solve must meet minimum consensus, inlier fraction, cheirality and numerical conditioning gates. `geometry` exposes these quantities; **they are not calibrated probabilities or covariance**, and a `valid` result is not a guarantee of accuracy. Learned metric scale, gyro bias, scene changes, moving objects, poor depth, and correspondence errors remain unmodeled. In particular, this measurement is correlated with the image and IMU inputs used by a downstream estimator; the output is not a ready-to-fuse independent observation. No learned confidence model or GT-derived selection is used.

For JSONL output from timestamped sensor data:

```bash
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$PY research/depth_translation_runtime/stream_npz.py sensor_frames.npz --stage expanded
$PY research/depth_translation_runtime/smoke.py
```

The CLI NPZ must contain `timestamps_ns` (integer vector), `frames0` (N×96×128 uint8), `Rcum0` (N×3×3), `K` (3×3 or `[fx, fy, cx, cy]`) and `Tbc` (4×4). It uses timestamps supplied by the file and never invents them. The smoke uses cached sensor frames only and synthetic timestamps solely to check API behavior; they do not represent flight timing. `smoke.json` records a successful sensor-only invocation, synthetic translation solve, lever-arm identity, duplicate timestamp rejection and gap reset. It is a bounded functional test, not an accuracy evaluation.
