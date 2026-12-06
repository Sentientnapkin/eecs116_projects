# Geometry-gated snace_vsc with embedded metric depth

`snace_vsc_gated_depth.wasm` uses the standard VIOBench ABI and has zero imports. It keeps the packaged estimator and A2 velocity anchors. At the end of frame 8 it tests the estimated camera displacement and the agreement of gyro-compensated KLT flow with a 4 m depth hypothesis. The gate uses surviving production tracks that were observed at the initial clone. The prior host prototype used a separate two-frame OpenCV KLT pass.

When enabled, the module runs the epoch-95 metric depth CNN on newly created clones from frame 9 until two seconds from the first frame. The network receives the live RGB image resized to 128×96 grayscale and calibrated ray planes. The filter samples its metric depth map at anchor observations and applies the existing log-depth MSCKF row with a 0.30 log-depth standard deviation. A depth map stays associated with its original clone. The module needs neither host depth predictions nor ground truth.

On the prior 32-flight local panel, both arms completed every flight with no fills. The CNN ran on six flights, including the five where the original host gate triggered. Pose and twist files matched the packaged control byte for byte on the remaining 26.

| Local panel | Packaged snace_vsc mean ATE | Gated depth mean ATE |
| --- | ---: | ---: |
| All 32 | 0.448 m | 0.463 m |
| 16 rooms | 0.325 m | 0.325 m |
| 8 warehouses | 0.482 m | 0.517 m |
| 8 forests | 0.663 m | 0.688 m |

Maximum measured step fuel was 2,726,727,883 for gated depth and 3,835,065 for the control. This includes local preprocessing, SIMD-enabled CNN inference, and filter work. The previous host-injected score of 0.429 m on this panel did not carry over to the standalone build. The experiments did not isolate the effects of track selection, evaluation input handling, and live inference. No server run was made.

From the repository root:

```sh
python3 research/submission_gated_depth/build.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/viobench check research/submission_gated_depth/snace_vsc_gated_depth.wasm
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/submission_gated_depth/evaluate.py
```

The result ledger is `summary.json`. The optional `--mode trace` logs gate decisions and inference frames. The separate `--mode forced` diagnostic bypasses the gate threshold and is excluded from the results above.
