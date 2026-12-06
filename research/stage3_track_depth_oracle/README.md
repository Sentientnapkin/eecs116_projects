# Track-centered depth oracle diagnostic

This is an offline, three-flight, 60-window diagnostic, with the same LK front end, frame pairs, learned checkpoint, and bounded translation solver as `stage3_depth_translation_geometry`. It changes neither the filter nor training. No TEST data, image archive members, server, or remote downloads are used. The rendered scene geometry, metadata, cached images, and checkpoint already exist locally. The samples and pair lists are in this directory.

For each LK source center, `render_tracks.py` casts a ray into the local scene using the original renderer and samples float32 optical-axis depth directly. It queries a second ray at the GT-projected point in the second camera; the track passes oracle visibility if that point is in-frame, in front, and the rendered second depth matches predicted Z within max(3 cm, 1% Z). This is GT-derived visibility, not a deployable visibility estimator. It checks visibility of the true surface, not correctness of the measured LK correspondence; correspondence errors remain in the solve. The integer-pixel comparison with the old float16 label maps gives 180/180 valid comparisons, median 0.00079 m, p99 0.00817 m, max 0.01173 m absolute difference. It checks three pixels per window; it does not by itself validate every subpixel ray. Pixels use the cache coordinate convention: a 128×96 pixel center `(u,v)` maps to original 320×240 `(2.5*(u+0.5)-0.5, 2.5*(v+0.5)-0.5)`; K undergoes the same half-pixel resize. The renderer's unchanged basis keeps returned depth aligned to the original optical axis.

All 1,352 LK centers are queried: 628 forest, 135 room, 589 warehouse; 601, 135, 589 respectively have positive rendered source depth and 448, 129, 563 pass oracle visibility. A ray may miss scene geometry, leave the second image, be occluded, or fail the depth agreement tolerance. Thus even an exact source query does not imply a usable two-view correspondence. There are only two forest and eleven room windows with fewer than six LK tracks; for GT rotation forest additionally has two windows reduced below six by depth/visibility and six with no robust consensus. Room has eleven too-few-track failures. Warehouse solves all 20. The low old GT coverage was largely due to its 4-neighbor valid-and-nonedge mask, but poor LK trackability and mismatches remain.

| Scene / arm | Success / 20 | Median endpoint error, m |
|---|---:|---:|
| Forest, exact depth + GT rotation | 10 | 0.103 |
| Forest, exact depth + gyro | 13 | 0.200 |
| Forest, learned depth + GT rotation | 15 | 0.341 |
| Forest, learned depth + gyro | 15 | 0.284 |
| Room, exact depth + GT rotation | 9 | 0.045 |
| Room, exact depth + gyro | 9 | 0.057 |
| Room, learned depth + GT rotation | 9 | 0.135 |
| Room, learned depth + gyro | 9 | 0.144 |
| Warehouse, exact depth + GT rotation | 20 | 0.095 |
| Warehouse, exact depth + gyro | 20 | 0.110 |
| Warehouse, learned depth + GT rotation | 20 | 0.087 |
| Warehouse, learned depth + gyro | 20 | 0.119 |

Across all scenes the unrestricted exact-depth arms solve 39/60 and 42/60 (GT and gyro rotations); learned-depth arms solve 44/60. Their coverage differs, so these aggregate medians do not constitute paired comparisons. For a controlled comparison, both depths use the same oracle-visible/learned-valid track indices, same solver and matching random hypotheses, and only windows where both solves succeed: GT rotation has 39 paired windows, median errors 0.071 m exact vs 0.126 m learned; gyro has 40, 0.117 m exact vs 0.145 m learned. Each pair list is in `results.json` under `summary.paired_gt.windows` or `paired_gyro.windows`, with scene lists in `by_scene`. Per-window `matched_track_indices` indexes source and target coordinates in the flight JSON files. Scene paired medians (exact vs learned) are forest 0.103 vs 0.350 m GT and 0.164 vs 0.313 m gyro, room 0.045 vs 0.135 m and 0.057 vs 0.144 m, warehouse 0.083 vs 0.092 m and 0.108 vs 0.106 m. These are small, selected subsets; the two rotations can have different successful window lists.

## Coordinate audit

The ground-truth CSV gives **body** poses. Camera position is `p_wc = p_wb + R_wb r_bc`; camera displacement from solved `t21` is `-R21.T t21`; body displacement is `R_bc @ camera_displacement - (R_wb0.T R_wb1 r_bc - r_bc)`. Its correct reference is `R_wb0.T @ (p_wb1 - p_wb0)`. Replacing the estimate with the exact pose-derived translation closes this identity below 9e-16 m over the windows. The earlier prototype additionally subtracted the lever-arm change from the already-body-origin reference; its published errors are therefore not directly comparable and should be recomputed. Both arms here use the GT body rotations for the lever-arm correction, including the gyro-rotation arm, and exact-depth visibility itself uses GT poses. This is an oracle screen, not an end-to-end gyro-only estimator. GT rotation and gyro rotation use the prior prototype conventions. Random-consensus sampling and failures affect pair membership.

## Reproduction

From the project root, using the existing local environments and GPU 5:

```bash
CUDA_VISIBLE_DEVICES=5 CUDAARCHS=90 \
CONTA_CACHE=/data/backups/rganapa/Sebastian/gen/conta \
HYPERLUX_CACHE_DIR=/data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/s1depthbuilds/cache \
XDG_CACHE_HOME=/data/backups/rganapa/Sebastian/gen/xdg \
HF_HOME=/data/backups/rganapa/Sebastian/hf OMP_NUM_THREADS=2 \
PATH=/data/backups/rganapa/Sebastian/venv-sim11/bin:$PATH \
/data/backups/rganapa/Sebastian/venv-sim11/bin/python -u research/stage3_track_depth_oracle/render_tracks.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage3_track_depth_oracle/solve.py
```

The source scripts fix the three flight IDs, 20 label indices and 0.5 s pairs; `render_tracks.py` uses a 256-camera, 1×1 ray batch. `results.json` gives per-arm failures, full windows, scene strata and exact paired lists; the three per-flight JSON files retain the per-track ray results. The latter use Python JSON NaN for misses/out-of-frame depths. Outputs are deterministic subject to numerical variation in GPU ray tracing and LK. This diagnostic is not an ATE, trajectory-filter, fuel, or runtime claim.
