# Depth translation integration

The local host runs the depth runtime with calibrated grayscale frames and a
gyro-derived orientation. Before the corresponding WASM step, it queues the
runtime's body-origin displacement through `DepthFactorHost.before_sensor_step`.
Use the same timestamps for the producer and the filter. The bridge associates
the older timestamp with an exact retained clone. It uses a caller-supplied
measurement standard deviation in meters and gates on the normalized innovation.

Build and verify from the repository root.

```sh
python research/depth_translation_fusion/build.py research/depth_translation_fusion/build
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/depth_translation_fusion/smoke.py research/depth_translation_fusion/build/out/solution.wasm
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/depth_translation_fusion/smoke.py research/depth_translation_fusion/build/out/solution.wasm --sensor-cache /data/backups/rganapa/Sebastian/gen3/agents/net/cache/val/s3v3va-wa-9300313.npz
```

The build uses a fixed ten-frame clone cadence and has a custom host ABI.
The first smoke checks factor acceptance, missing-clone handling, and rejection
of an outlier. The second passes a real expanded-checkpoint prediction into the
WASM update using a synthetic estimator feed. Keep these transport checks
separate from an accuracy claim. The production release still needs synchronized
episode playback, an on-module inference path, and regression checks of ATE,
clone matching and peak fuel.
