# Stage 3 depth/translation geometry screen

Standalone offline diagnostic only; no estimator integration. The detached CPU run processes the fixed 60 windows: 20 labeled older endpoints from each of forest `9300479`, room `9300009`, and warehouse `9300313`. Each endpoint is paired with cached grayscale at cache index `+2` (exactly 0.5 s). The front end uses measured OpenCV pyramidal LK tracks with forward/backward rejection; it does not reuse or claim MSCKF tracks.

For each retained track, older optical-axis depth creates `X1 = Z1 K^-1 [u1,v1,1]`. With known relative camera rotation `R21`, the solver estimates metric `t21` from `b2 × (R21 X1 + t21) = 0`, using a bounded 180-hypothesis three-track consensus and Huber refinement. Output camera-center displacement is `-R21.T @ t21`; it is converted to older-body coordinates with the cached camera/body rotation and lever arm. GT poses are diagnostics only. The gyro rotation is built from the cache's raw gyro prefix and camera extrinsic. Failed windows remain in the result and count against coverage.

## Initial bounded results

| Depth / rotation | Successful windows | Coverage | Median endpoint norm error | Median direction error | Median speed-equivalent error |
|---|---:|---:|---:|---:|---:|
| Rendered GT depth + GT rotation | 7/60 | 11.7% | 0.075 m | 5.84° | 0.149 m/s |
| Rendered GT depth + gyro rotation | 7/60 | 11.7% | 0.091 m | 7.17° | 0.181 m/s |
| Expanded learned depth + GT rotation | 44/60 | 73.3% | 0.136 m | 6.07° | 0.271 m/s |
| Expanded learned depth + gyro rotation | 44/60 | 73.3% | 0.150 m | 10.12° | 0.301 m/s |

The only exact direct-model overlap in the frozen Stage 2 translation validation records is warehouse `9300313`. On the exact same 20 pairs, its direct learned displacement had 0.181 m median endpoint error. Geometry with learned depth had 0.090 m with GT rotation (16/20 better) and 0.127 m with gyro rotation (14/20 better), both at 20/20 coverage. The direct model's best checkpoint was selected on a validation set that included this flight, so this is a diagnostic comparison rather than an independent holdout claim. The direct baseline is not present for the other two fixed flights, so no cross-scene head-to-head conclusion is available.

Performance varies sharply by scene: learned-depth/GT-rotation coverage and median error were forest 75% / 0.359 m, room 45% / 0.135 m, warehouse 100% / 0.090 m. Rendered GT depth often could not be sampled at tracked points: only 7/60 windows solved successfully. This appears as actual mask/edge/track coverage loss; it is not repaired with oracle visibility. In the forest none of the 20 GT-depth windows had enough valid tracked depth points to solve.

`stratified_summary.json` reports coverage and failure reasons by flight, depth range, sampled exposure proxy, and measured LK trackability. Exposure is only a blur proxy, not a direct blur measurement. The depth bins use median valid non-edge optical-axis depth in the older labeled frame. Small strata should not be read as stable effects.

## Artifacts and rerun

- `prototype.py`: resumable 60-window geometric measurement.
- `launch.py`, `launcher.json`, `run.log`: detached CPU launcher and status.
- `results.json`, `partial.json`: per-window results and incremental checkpoint.
- `direct_baseline.py`, `direct_baseline.json`: exact-pair CPU inference for the one available direct-model flight.
- `summarize.py`, `stratified_summary.json`: scene/depth/exposure/trackability summaries.

Resume with `/data/backups/rganapa/Sebastian/venv-teacher/bin/python launch.py` from this directory. It reads existing caches and checkpoint files only; no rendering or training is performed.

The screen establishes that depth-based metric translation can beat a direct learned displacement on one available same-pair scene, but GT depth support is too low and results vary too much across scenes to justify a larger geometry-dependent model yet. This is not a filtered trajectory metric, estimator result, ATE, fuel measurement, or WASM claim.
