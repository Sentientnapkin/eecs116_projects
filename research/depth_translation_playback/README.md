# Synchronized local playback

This connects the sensor-only depth runtime and isolated WASM factor bridge in lockstep. It is an offline diagnostic on local generated VAL flights that were used to select the depth model; it is not a held-out or server evaluation. The original estimator source and current best are not modified. Both arms instantiate the exact same `depth_translation_fusion/build/out/solution.wasm`; only the on arm receives factors.

`playback.py` reads the stored exposure CSV, camera calibration, image at the current exposure, and IMU data. It matches pinned VIOBench `Episode.imu_window` selection (including its 1 μs tolerance) and rejects an episode if that selection contains a post-exposure sample. Gyro orientation is integrated from delivered gyro only, using the previously received value as a zero-order hold between samples and from the latest sample to the exposure; it has no future samples, bias correction, ground-truth rotation, or interpolation from a future sample. Exact relative integer nanosecond exposure timestamps are read from CSV; playback verifies conversion to the guest's double seconds round-trips to the same nanoseconds. The producer is called at frame 0 and every tenth frame thereafter, and the fixed-ten-frame isolated filter clone cadence is the same. Valid results queue before their ending step using the matching frame times. Counts distinguish runtime failures, queue failures, accepted factors, rejected factors, missing clones and missed endpoints.

The guest image uses the pinned runner's 640-to-320 area resize and RGB conversion. The checkpoint input follows the original `research/single_model/learned_c/prep2.py` training cache: 320×240 RGB channel mean, area resize to 128×96, then round half up. The first eight phase-zero cached warehouse images matched this conversion byte-for-byte. Intrinsics use pixel-center scaling and extrinsics come from the episode camera calibration. The trajectory ground truth is loaded only after both estimator arms finish and is used solely for the unaligned camera-relative ATE score. Valid finite outputs are checked by the pinned sandbox for every step. The 0.35 m factor sigma and 11.345 innovation gate are fixed smoke settings, not calibrated uncertainty; there was no parameter tuning here. The host computation and runtime inference are outside WASM fuel accounting. ATE scores are per-flight root mean squared 3D position error without alignment; a short prefix is not a full flight metric.

A bounded warehouse smoke:

```bash
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$PY research/depth_translation_playback/playback.py /data/backups/rganapa/Sebastian/gen3/out/keep/s3v3va-wa-9300313.zip research/depth_translation_playback/smoke --frames 80
```

The recorded smoke has 80/80 finite states in each arm, seven valid and queued factors, seven accepted, zero missing clones, and off/on ATE 0.483/0.462 m. Results and individual factor events are in `smoke/result.json`; full state arrays are in `smoke/trajectories.npz`.

The detached fixed check is `release_check.py`: warehouse, room and forest VAL episodes, at most 1,200 frames and 600 wall-clock seconds per episode, sequentially. It writes resumable progress metadata to `release_check/status.json`, a log and result per episode, and its shell PID to `release_check.pid`. Re-running the script starts the fixed list again, rather than resuming it. No parameter search is performed. A valid factor/finite-state smoke establishes wiring, not that the factor improves trajectory accuracy or is safe for deployment.

The completed three-flight check produced these paired, unaligned ATEs:

| Flight class | Factor off | Factor on | Accepted / queued |
| --- | ---: | ---: | ---: |
| Warehouse | 1.578 m | 1.534 m | 114 / 114 |
| Room | 0.799 m | 0.852 m | 44 / 45 |
| Forest | 0.407 m | 0.655 m | 97 / 98 |

Every arm produced 1,200 finite states per flight; there were no missing clones or missed endpoints. The factor worsened the room and forest trajectories in this small selected validation sample. The result does not support promoting the factor; the host sigma is uncalibrated, the producer shares image and IMU information with the estimator, and the three examples are not independent of depth-model selection.

## Full-depth measurement cadence

`cadence.py` waits for the full checkpoint and runs the same three local VAL
flights on an isolated `snace_vsc` bridge. All measurements use the exact
five-frame displacement window. In the one-frame clone group, compare a
factor-off control against updates every 1, 2, 5, 10, 20, and 40 frames. The
five-frame clone group compares its own control against every 5, 10, 20, and 40.
Each group keeps its clone policy, A2, and diagnostic 0.35 m covariance
fixed. Short windows with too few tracks skip depth inference. The every-frame
arm deliberately exercises overlapping measurements.

The host computes each eligible depth-plus-geometry measurement once and
feeds it to the scheduled arms. Reports include per-arm ATE, actual CNN
calls, acceptance, filter WASM fuel, and host geometry/inference time.
Whole-module depth fuel requires a subsequent C port and scheduling check.

```sh
python research/depth_translation_fusion/build.py research/depth_translation_playback/cadence_builds/clone1 --base snace_vsc --clone-every 1
python research/depth_translation_fusion/build.py research/depth_translation_playback/cadence_builds/clone5 --base snace_vsc --clone-every 5
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/depth_translation_playback/cadence.py --smoke
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/depth_translation_playback/cadence.py --detach
```

The expanded-checkpoint smoke passes both schedules on a 41-frame warehouse
prefix. The full run writes `cadence_full/status.json` and a receipt per
flight and clone policy.
