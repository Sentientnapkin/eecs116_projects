# Dense depth query diagnostic

This is a local Python sidecar diagnostic over the already-rendered full-flight
maps in `../depth/out`. It does not change production source, evaluator inputs,
or Wasm. Depth values are metric optical-axis Z at the renderer timestamp.

`query_dense_depth.py` maps full-resolution feature coordinates to renderer
pixel centers using `(u+0.5)*0.5-0.5`, then samples bilinearly only when all
four corners are valid, finite, positive, and have spread no larger than
`max(0.03 m, 1% of median Z)`. This rejects invalid and likely cross-surface
interpolation. The QR/Jacobian code in the previous experiment is unchanged.

## Checks run

Each of the three frozen screen flights received 10,000 seeded random queries
and a replay of the saved baseline observation trace. The warehouse plumbing
flight `9300300` also received a replay of the actual observations logged during
the changed-trajectory finite10 run. The Python query and separate scalar
reference agreed exactly on values and acceptance for every random sample.

| Flight / query set | Lookups | Hits | Invalid | Discontinuity | Bounds |
|---|---:|---:|---:|---:|---:|
| Room `9300005`, baseline trace | 7,717 | 6,057 | 0 | 1,660 | 0 |
| Warehouse `9300305`, baseline trace | 11,294 | 2,672 | 0 | 8,622 | 0 |
| Forest `9300457`, baseline trace | 7,889 | 1,264 | 870 | 5,755 | 0 |
| Warehouse `9300300`, changed finite10 run | 9,379 | 6,043 | 0 | 3,336 | 0 |

The changed-trajectory warehouse hit coverage is 64.43% under the bilinear
continuity gate. The three screen traces are baseline tracker observations;
they are not changed-trajectory traces. Random-query acceptance totals and
float16 precision bounds are recorded per flight in the neighboring JSON files.

The saved labels are float16. Renderer float32 labels were not retained, so a
direct measured float16-vs-renderer-float32 error is unavailable. Reported
precision is the half-ULP worst-case representation bound: maximum relative
bound is 0.04883% for each map; maximum absolute bound varies with the depth
range (room 1.95 mm, warehouse `9300305` 15.63 mm, forest 31.25 mm, warehouse
`9300300` 15.63 mm). Float16 is therefore quantified but not described as
exact.

## Boundary and next gate

This validates query math on the disk-backed local path, including one actual
changed warehouse trajectory. It does not supply depth to the Wasm estimator,
prove native/Wasm parity, verify OR=0 or active-off parity after a transport
change, or run a dense-depth filter update. Thus it cannot establish depth-row
correctness or ATE effects. The previous covariance-aware whitened depth row
and QR/Jacobian math remains untouched. No LOCALGT truth is deployed and no
hidden evaluation is used.

The full maps occupy about 240.9 MB compressed on disk and represent about
184.3 MB of float16 depth pixels for the three flights, before masks/metadata.
This local sidecar is not a Wasm transport and has no Wasm fuel or upload cost.
`../storage/capacity_gate.py` was not present under the supplied workspace or
the searched Sebastian directory, so the referenced 579 GB gate could not be
independently re-read in this run. No new renders, copies, training, downloads,
or large C initializers were made.

Reproduce from the workspace root (using the existing NumPy environment):

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/dense_depth/query_dense_depth.py --map research/stage1_20261128/depth/out/s3v3va-ro-9300005_depth320.npz --trace research/stage1_20261128/depth/track_depth_trace_s3v3va-ro-9300005.txt --out research/stage1_20261128/dense_depth/room.json
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/dense_depth/query_dense_depth.py --map research/stage1_20261128/depth/out/s3v3va-wa-9300305_depth320.npz --trace research/stage1_20261128/depth/track_depth_trace_s3v3va-wa-9300305.txt --out research/stage1_20261128/dense_depth/warehouse.json
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/dense_depth/query_dense_depth.py --map research/stage1_20261128/depth/out/s3v3va-fo-9300457_depth320.npz --trace research/stage1_20261128/depth/track_depth_trace_s3v3va-fo-9300457.txt --out research/stage1_20261128/dense_depth/forest.json
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/dense_depth/query_dense_depth.py --map research/stage1_20261128/depth/out/s3v3va-wa-9300300_depth320.npz --trace research/stage1_20261128/depth/measurement_runs/finite10-07af9f54/s3v3va-wa-9300300/report/logs/dc7e1f94d9607a595e7d8468dab5ea0eeaae273b/stderr.txt --out research/stage1_20261128/dense_depth/warehouse_changed.json
```

No detached work remains running.
