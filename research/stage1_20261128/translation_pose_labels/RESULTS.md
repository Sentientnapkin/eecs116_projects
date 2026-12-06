# Finite translation pilot labels

## Result

Built actual finite-displacement examples for three cache-backed TRAIN flights and three cache-backed VAL flights. The train source uses the exact `net/cache/train` membership and the validation source uses `net/cache/val`; all six IDs were checked against their correct split. The frozen 24-flight screen and 24-flight confirmation cohorts were excluded from both selected groups. TEST745 was not opened.

The resulting shards are the six per-flight NPZ files in this directory. They contain **1,431 TRAIN rows and 1,431 VAL rows** (717 K5 and 714 K10 per split), with zero rows dropped for timestamp or IMU-window failures. Total materialization is **14,565,727 bytes**, below the 100 MB pilot limit. Train ground-truth metadata was read through **7,512,192 bytes of HTTP ranges**; the original video ZIPs were never downloaded. Validation metadata was extracted from ZIPs already present under `gen3/out/keep`.

| Split | Flight IDs | Rows | Source |
|---|---:|---:|---|
| TRAIN | `s3v3tr-fo-9308700`, `s3v3tr-ro-9301288`, `s3v3tr-wa-9306200` | 1,431 | cached train images + HF metadata-only ZIP ranges |
| VAL | `s3v3va-fo-9300452`, `s3v3va-ro-9300009`, `s3v3va-wa-9300300` | 1,431 | cached val images + local keep ZIP metadata |

## Alignment and label convention

The cache writer at `research/single_model/learned_c/prep2.py` forms `frames0` from source frame indices `0, 5, 10, ...` and `frames2` from `2, 7, 12, ...`; the pilot uses only `frames0`. Thus cached image index `j` maps to source camera frame `5*j`, K5 maps to the next cached image, and K10 maps two cached images ahead. Each NPZ stores the endpoint indices and exposure-midpoint times, calibration, raw causal IMU ranges, IMU summaries and masks, plus separate label-only arrays.

The source reader defines `ground_truth` as the body/IMU pose in world coordinates and `T_body_camera` as the camera-to-body transform. The labels use finite pose differences at the camera timestamp endpoints:

```text
body:   R_world_body(t0).T @ (p_world_body(t1) - p_world_body(t0))
camera: R_world_camera(t0).T @ (p_camera(t1) - p_camera(t0))
```

For the camera label, the calibrated camera center is computed at both endpoints from `p_camera = p_world_body + R_world_body @ t_body_camera`. This verifies the body/camera convention against `viobench/tools/datasets/storage.py` and the `Episode` docstring rather than assuming a camera pose in the GT CSV. Camera timestamps are mid-exposure per the dataset ABI. Each pose is interpolated at the exact frame timestamp; the maximum nearest stored GT timestamp offset is recorded per flight in `metadata_join_receipt.json`.

Input arrays are prefixed `input_`; labels are only in `label_gt_*`. IMU values remain raw physical accelerometer and gyro readings, with a 12-value mean/std summary and explicit mask. Only samples within `[t0,t1]` are included. The model smoke assembled its inputs exclusively from the two image endpoints and the IMU summary; GT labels were used only as the loss target.

## Verification

Identity and rotated-frame geometry checks passed. The loader checked endpoint bounds, horizon durations, finite values, mask shape, label shape, and each raw IMU timestamp against its inclusive endpoint interval. All 2,862 examples passed; there were no timestamp-window or short-IMU drops. A four-example TRAIN batch ran through the existing lightweight prototype from `translation_model_data/build_pilot.py` on CPU with finite loss and gradients. This is a data-loader and forward/backward smoke only; no model training or performance claim was made.

`status.json` contains row counts, drop reasons, range and output byte counts, source/cache hashes, pose-offset receipts, and smoke output. `metadata_join_receipt.json` records the HF expected archive hashes, local validation archive hashes, cache hashes, and each selected flight's source provenance.

## Reproduction

Use the NumPy-enabled teacher environment. The capacity reservation is 256 MiB and was released after the pilot completed.

```bash
python research/stage1_20261128/storage/capacity_gate.py check
python research/stage1_20261128/storage/capacity_gate.py reserve stage1_translation_pose_labels 268435456
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/translation_pose_labels/launch.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/translation_pose_labels/real_batch_smoke.py
python research/stage1_20261128/storage/capacity_gate.py release stage1_translation_pose_labels
```

The launch command detaches the bounded metadata-fetch worker and prints its PID. It has a hard 21 MB total HTTP-range cap and a 7 MB per-archive cap. No whole remote ZIP is downloaded. The builder SHA256 and source/model artifact hashes are in `status.json`.
