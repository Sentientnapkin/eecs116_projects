# Clone-driven K5 schedule and host inputs

These are development diagnostics, not deployment or independent confirmation. Original flight ZIPs are read locally. `dense.py` reconstructs every one of 1,195 valid exposure pairs, using original measured IMU, calibration and endpoint pixels; it performs the same area resampling, gyro integration, normalization and frozen checkpoint inference as the existing cache. Ground truth is isolated as a label: interpolated world-from-body pose at exposure time, converted to older-body displacement. It is not used as input. No live WASM inference is implemented. Predictions become available only at the endpoint.

`<flight>_dense.json` contains rows in increasing anchor-frame order: `anchor_frame`, `endpoint_frame`, exact `anchor_time_s` and `endpoint_time_s`, `prediction_body_m`, `interpolated_gt_body_m`, and `input_sha256`. `clone_events.py` records every pre/post-vision clone identity and timestamp in `<flight>_clone_events.json`; `clone_events` identifies newly created production clones. It greedily schedules a+5 when a is at least the preceding scheduled endpoint, whether or not the factor would later be accepted. Selected windows therefore do not overlap in their interiors. `retained_pre_vision` checks the same clone ID and exact timestamp. A2 and adaptive cloning remain enabled.

| Flight | Clone creations | Nonoverlap K5 candidates | Anchor retained before vision | Max nearest GT sample offset |
|---|---:|---:|---:|---:|
| room 9300030 | 300 | 150 | 150 | 0 ms |
| warehouse 9300313 | 206 | 196 | 196 | 2.5 ms |
| forest 9300485 | 203 | 198 | 198 | 0 ms |

The 239 earlier stride-five labels per flight reproduce interpolated truth within 2.91e-8 m componentwise; phase-zero source images and gyro prefix are byte-identical to the cache, and corresponding predictions differ by at most 2.24e-7 m. The GT sample spacing is at most 5 ms. Interpolation cannot remove simulator truth, exposure, calibration or model error; this is a best available proxy, not an exact physical oracle. Detailed receipts are in each JSON.

`replay.py` recomputes the schedule causally from each arm's own clone creation events; factors are applied before endpoint vision, with sigma 0.08 m per axis and gate 11.345. Off has identical source instrumentation and scheduling but no factor; oracle and learned can change later clone schedules. For every event, `[endpoint_frame, anchor_frame, clone_id_or_minus_one, status]` is recorded. Status 2 is accepted, 3 rejected by update, 4 missing anchor, 5 timestamp failure, 6 eligible off-control, 7 queue failure. Factor changes are diagnostic host injections and guest fuel excludes host inference. See `<flight>_replay.json` for per-arm schedules, events and ATE. Builds issued filesystem clock-skew and a compiler lost-track buffer warning; all completed runs must be checked in the receipts.

Reproduce from repo root, one flight at a time, with single-thread CPU:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$PY research/translation_epoch74_vsc/k5_cycle/schedule/clone_events.py --flight s3v3va-ro-9300030
$PY research/translation_epoch74_vsc/k5_cycle/schedule/dense.py --flight s3v3va-ro-9300030
$PY research/translation_epoch74_vsc/k5_cycle/schedule/replay.py --flight s3v3va-ro-9300030
```

Repeat for `s3v3va-wa-9300313` and `s3v3va-fo-9300485`. The JSONs are needed by the shadow and perturbation investigations. Runs are development-only; no fixed-history comparison, post-vision update, or inference fuel is claimed here.

## Dynamic replay results

Each row spans 59.95 seconds. Counts are accepted/candidate (off shows eligible/candidate). The three flights had no missing anchors or time mismatches. Oracle and learned schedules use their own feedback-altered clone histories.

| Flight | Off ATE m; eligible | Oracle ATE m; accepted | Learned ATE m; accepted | Learned updates/s |
|---|---:|---:|---:|---:|
| room 9300030 | 0.1433; 150/150 | 0.1918; 150/150 | 0.1183; 149/150 | 2.49 |
| warehouse 9300313 | 1.9616; 196/196 | 1.1910; 197/197 | 0.6847; 196/196 | 3.27 |
| forest 9300485 | 0.3028; 198/198 | 0.3813; 198/198 | 0.4137; 198/198 | 3.30 |

Learned worsens forest despite full acceptance; oracle worsens room and forest. Warehouse improves for both measurements but the prior sparse pilot's large random response makes perturbation controls essential. These three inspected flights cannot establish reproducibility or a causal neural-information advantage.
