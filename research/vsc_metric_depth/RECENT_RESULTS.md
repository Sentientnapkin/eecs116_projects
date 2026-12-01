# Recent metric-depth results for snace_vsc

All accuracy values are mean unaligned ATE in meters. The production submission scored **0.391 m at 3.83M peak fuel** on the server. The experiments below use separate local validation cohorts.

## Depth integration and startup

The initial three-flight screen found that a coupled CNN log-depth row improved warehouse **0.802 → 0.435** and forest **1.442 → 1.047**, while room worsened **0.205 → 0.453**. Weak-geometry-only recovery left the trajectories unchanged. [Three-flight results](update/RESULTS.md)

| 24-flight local proxy | Mean ATE | Six hardest baseline flights |
| --- | ---: | ---: |
| Depth off | 0.651 | 1.521 |
| Exact rendered depth, seed only / continuous row | 0.668 / 0.649 | 1.459 / 1.170 |
| CNN depth, seed only | 0.659 | 1.401 |
| CNN depth, continuous row, 0.10 / 0.30 log-depth σ | 0.852 / 0.743 | 1.165 / 1.342 |
| **CNN depth row, first 2 s, 0.30 log-depth σ** | **0.582** | **1.121** |

Startup-only depth helped 11 flights, hurt 12, and tied one. The paired 95% interval for the mean change was **−0.216 to +0.056 m**. The four flights whose assets were absent from both training and checkpoint selection worsened by **0.043 m** on average. [24-flight results](followup/RESULTS.md)

## Independent flights and gating

The 32-flight confirmation set has 16 rooms on unseen assets and eight forests plus eight warehouses on known assets with new trajectories. Gate design used the earlier 24 flights.

| 32-flight confirmation policy | Overall | Room | Warehouse | Forest |
| --- | ---: | ---: | ---: | ---: |
| Depth off | 0.448 | 0.325 | **0.482** | 0.663 |
| Full CNN depth, first 2 s | 0.469 | 0.325 | 0.503 | 0.726 |
| Exact rendered depth, first 2 s | 0.489 | 0.321 | 0.545 | 0.769 |
| CNN pooled to 4×3, first 2 s | 0.486 | 0.326 | 0.634 | 0.656 |
| First-image warehouse gate | 0.451 | **0.319** | 0.503 | 0.663 |
| First-image forest-or-warehouse gate | 0.470 | 0.325 | 0.503 | 0.726 |
| Delayed startup on every flight | 0.466 | 0.337 | 0.551 | 0.641 |
| **Geometry-gated startup** | **0.429** | 0.325 | 0.485 | **0.582** |

The forest-or-warehouse classifier identified all 32 scene labels correctly. The geometry gate instead checked for translation and consistent gyro-compensated feature motion suggesting distant structure after **0.4 s**. It activated on **five flights**, improving four and degrading one. Mean change was **−0.019 m** with a paired 95% interval of **−0.047 to +0.001 m**. Peak WASM filter fuel rose from **3.84M to 3.92M**. The gate and CNN ran on the host, so their costs are excluded. [Confirmation results](confirmation/summary.json) · [Gate results](gates/RESULTS.md)

**Takeaway.** Continuous depth and scene-label gates failed to improve overall ATE. Geometry-gated startup is the strongest candidate so far, with gains concentrated in three forest flights. Freeze its thresholds and check new forest and warehouse assets before porting to C. The standalone scalar CNN still costs **7.50B fuel per inference**, leaving deployment cost unresolved. [CNN inference benchmark](../depth_wasm_inference/README.md)
