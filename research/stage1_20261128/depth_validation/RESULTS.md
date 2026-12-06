# Corrected full-map depth oracle screen

## Three-class smoke gate and independent warehouse positive

The corrected lookup keeps the feature pixels in their guest-native 320x240 domain. The C lookup and the independent Python reference both use the full 1200x240x320 float16 map, reject any invalid sample in the 2x2 neighborhood, interpolate metric optical Z, and use the middle-two median for the continuity gate. The Python preflight independently reads each local ZIP's native sensor intrinsics, applies the guest resize (`fx,fy *= 0.5`; `cx,cy = (c+0.5)*0.5-0.5`), and verifies the result against the renderer NPZ K. Forest's invalid mask is retained in the float16 payload (5.944% invalid). 10% is the assumed sigma fraction; no sensor-noise perturbation was injected.

OR=0 hash and the OR=1 depth-off hash exactly match the frozen audit hashes. For every pilot episode, the depth-off ATE equals its episode-specific fixed-clone anchor exactly. The active full-map results are:

| Episode | Class | Anchor ATE (m) | Corrected active ATE (m) | Delta (m) | Lookup hit / attempt | Rows applied | Gate fallback |
|---|---|---:|---:|---:|---:|---:|---:|
| 9300005 | Room | 0.25119 | 0.22502 | -0.02617 | 592 / 1,254 | 566 | 26 |
| 9300305 | Warehouse | 0.38626 | 0.35574 | -0.03052 | 509 / 1,779 | 499 | 10 |
| 9300457 | Forest | 0.31793 | 0.33965 | +0.02172 | 188 / 1,517 | 159 | 29 |
| 9300300 | Warehouse positive, outside the three | 0.88669 | 0.41072 | -0.47597 | 806 / 1,596 | 794 | 12 |

Across the three-class gate, the mean ATE delta is -0.01166 m (median -0.02617 m; worst +0.02172 m). This small three-flight sample does not establish an architecture win. Lookup coverage is materially lower in the forest flight, where the invalid-mask and discontinuity gates reject more points. The separate warehouse positive matches the corrected audit result.

The current evaluator logs do not expose per-feature normalized innovation statistics, so NIS is not inferred from ATE or DROW counters. The 24-flight continuation will add diagnostic-only per-track combined innovation logging and summarize NIS distributions. DROW counters are attempts, hits, misses, rows added/applied, gate rejects, and visual-only fallbacks. No noise arms have run.

## Provenance and current continuation

- Inputs: local existing ZIPs under `gen3/out/keep` and full-resolution depth NPZs under `../depth/out`; no downloads.
- Corrected lookup source: `../depth_fusion_audit/builds/warehouse_dense_finite10/src/solution.c` semantics, rebuilt from `../depth/builds/r4_depth_oracle.c` with direct guest pixels and true median.
- Active maps: float16 binary staged temporarily under `/dev/shm` and deleted after each build; active diagnostic Wasm removed after its report is received.
- Capacity preflight passed at 333,383,860,224 occupied bytes against the 600,000,000,000-byte cap.
- The 24-flight 8-per-class continuation is prepared separately; 10% remains an assumption, not injected noise.
