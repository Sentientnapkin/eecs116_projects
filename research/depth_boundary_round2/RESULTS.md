# Depth boundary geometry audit

## Scope and method

This audit reads the frozen expanded 8 asset validation manifest and the exact snace6e1 MSCKF track dump. For each track it joins by `source_camera_index`, applies the comparison pipeline's pixel-center transform to 128×96 labels, and evaluates all 2,614 samples. Each local patch is unprojected using the shard's calibrated K and fit with an orthogonal 3D plane over valid 5×5 pixels. Plane residual, depth spread, largest sorted-depth gap, and adjacent jump are descriptive geometry indicators; none is treated as visibility ground truth.

The audit also runs the frozen bootstrap and expanded checkpoints on CPU and scores every track under separate masks: center valid and in range, 3×3 valid, and current strict 3×3 valid plus no marked edge. The strict-mask counts exactly reproduce the exported comparison's 271/2,614 accepted track coverage. This per-sample aggregate differs from the comparison's average over scored frames.

## Findings

- Current training labels exclude marked edges before loss pooling. The expanded preflight reports 65.5% of train pixels excluded overall: 92.6% forest, 39.5% room, and 64.4% warehouse. Across the eight validation assets, the valid in-range marked-edge fraction ranges from 25.5% to 92.5%.
- Among the 2,614 MSCKF samples, 2,581 have a valid in-range center. A 3×3 validity-only check retains 2,503; adding the edge rejection leaves 271 (10.37%). Of those 2,503, 2,232 are rejected because at least one 3×3 pixel is marked edge; 189 of these have an unmarked center and only a neighboring edge flag.
- The blocked edge neighborhoods are mostly geometrically complex in this audit. Using a deliberately strict descriptive indicator (5×5 plane RMS below 0.5% of median Z and largest sorted-depth gap below 2% of median Z), only 74/2,232 meet it: forest 1/1,064, room 11/252, warehouse 62/916. This is a useful warning that the boundary rule drops some locally smooth patches, especially in warehouse scenes, but it is not strong evidence to broadly disable edge masking. Forest's blocked patches have much larger depth spread and discontinuity indicators than admitted patches.
- The expanded checkpoint's all-valid dense evaluation is 32.0% macro AbsRel across the fixed eight assets, versus 28.3% on interiors and 32.7% on marked edges. The small edge/interior difference does not establish that adding edge targets would improve training; marked-edge regions are heterogeneous and comprise a large part of the raster.
- CPU sparse scores on all center-valid/in-range track samples are 29.3% AbsRel for expanded and 50.7% for bootstrap, at 98.74% coverage. Restricting to the current strict mask gives 17.4% and 32.6%, respectively, at 10.37% coverage. This is an explicit coverage/error tradeoff: the low strict-mask error cannot be generalized to all live features.

## Decision

The audit does not support removing the edge mask or launching a training ablation yet. It finds a small subset of potentially useful smooth warehouse/room neighborhoods, but the geometry-only test cannot establish surface identity or visibility, and the majority of edge-affected track neighborhoods show substantial local depth structure. Preserve the current checkpoint and trainer. If a follow-up is authorized, a narrowly scoped one-factor experiment should compare the existing policy with a conservative plane-residual based replacement on training labels, retaining the same split, epochs, and independent all-valid evaluation; it should not simply turn edge masking off.

## Artifacts and reproducibility

- `audit.py`: CPU-only geometric and all-track checkpoint audit.
- `audit_results.json`: complete per-asset pixel counts, per-track geometric measurements, masks, and checkpoint scores.
- Inputs: `stage2_depth_full/dataset_manifest_expanded.json`, immutable validation shards, `stage2_depth_feature_eval/msckf_e1/snace6e1_track_dump.json`, and the two existing best checkpoints. No renderer, GPU, training process, or live model files were changed.
