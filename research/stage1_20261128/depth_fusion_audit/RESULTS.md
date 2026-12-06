# Independent depth fusion regression audit

## Finding

The prior dense lookup applies a 640-to-320 pixel-center transform to coordinates that are already in the guest's 320x240 pixel domain. The input episode is stored at 640x480, but the runtime calls `Episode.guest_config((320,240))`: `viobench/tools/datasets/episode.py` rescales `fx,fy,cx,cy` before `init`. For warehouse `9300300`, native intrinsics `[357.8151,357.8151,319.5,239.5]` become `[178.9075,178.9075,159.5,119.5]`, matching the renderer depth map K exactly. The guest exports `frame_width() == 320`; the actual C front end is `IMG_W=320`, stores observations as `(pixel-c)/f`, and reconstructs pixels as `fx*o.x+cx`. Example logged observation coordinates include u=308.18, which is already near the right edge of the 320-pixel image. `run_pilot.py` and `query_dense_depth.py` then halve these coordinates a second time.

The old parity check compared C and Python implementations of the same second half-scale, so its exact agreement did not establish correspondence to runtime pixels. It also missed a separate continuity-gate mismatch: the dense estimator C used `(min+max)/2` as a four-neighbor “median,” while the Python reference used the middle-two median. Both errors are corrected in the isolated audit implementation. The C/Python corrected lookup now matches on 10,000 seeded random coordinates, all 8,811 baseline trace observations, and all 9,379 changed-trajectory observations; maximum value error is zero (`direct_query_parity.json`).

## Independent geometry checks

`physical_toy.py` uses the actual episode camera-to-body calibration and C `camera_pose` composition with a nonidentity body rotation, camera lever arm, and known metric point. The optical-Z residual at the true point is exactly 0 m; reconstructed pixel coordinates are in 320x240; backprojected ray direction error is 1.2e-16; analytic rotation, position, and landmark Jacobians agree with central differences to at most 8.1e-10. This independently checks physical frame conventions, not only a Jacobian against its own implementation.

The pre-update trace residual audit joins actual DTR observations to the renderer map at the corrected native pixel. On the prior finite10 changed-trajectory trace, 4,733/9,379 observations have a valid continuous query; for those, renderer Z minus the filter's triangulated predicted Z has median 0.152 m, median absolute residual 0.623 m, and p90 absolute residual 3.77 m. These are state/association residuals, not a sensor-noise estimate.

A second proxy triangulates grouped tracked pixels under renderer `T_wc` poses and compares anchor optical Z with the map lookup. Among tracks with median reprojection <=3 px, native-coordinate lookup has median absolute difference 0.174 m (baseline trace, 284 tracks) and 0.239 m (finite10 changed trace, 283 tracks). Applying an extra half-scale instead gives 1.83 m and 1.77 m, respectively. This is explicitly a GT-pose triangulated track proxy, not renderer exact-correspondence truth; its long-tail reprojection and depth errors remain sensitive to track association, exposure blur, and pose/timing error (`gt_pose_track_proxy.json`).

## Update math and filtering audit

Source review found the scalar depth row appended to the visual rows before the landmark nuisance QR. Visual residuals/Jacobians are in normalized image coordinates; the depth residual/Jacobians are multiplied by `(PIXEL_STD/fx)/sigma_z`, with `sigma_z=max(0.10*z,5 mm)`. Therefore the rows enter QR in common whitened units, and the existing final `PIXEL_STD/fx` variance is consistent. The depth row contributes its landmark Jacobian to the nuisance QR and its anchor-clone pose Jacobian to the state rows. The subsequent EKF update computes `H P` and updates the full covariance, retaining cross-correlations. The depth observation depends only on relative camera-to-point geometry, so it does not create a world-position/yaw anchor. Clone frame identity is stored at clone creation and looked up by the retained observation clone id; earlier trace evidence reports zero clone/frame mismatches and zero missing-clone selections.

No demonstrated physical-association, frame-convention, Jacobian, whitening, nuisance-elimination, or covariance-cross-correlation defect remains after the lookup fix. The 10% sigma is still only an assumption: renderer labels have no injected noise, and track/map disagreement contains pose, association, timing, and blur effects. This one episode cannot calibrate that sigma or establish a cross-class improvement.

## Final corrected warehouse rerun

A diagnostic-only Wasm build embeds the existing 1200x240x320 float16 warehouse map via assembler `.incbin` (212,297,270-byte module; temporary 184,320,000-byte raw staging file under `/dev/shm`, removed after the run). The capacity gate passed with 333,383,860,224 occupied bytes against the 600,000,000,000 cap. No full render, training, downloads, upload/deploy, production-source edit, or hidden evaluation occurred.

Parity gates passed before the active run: OR=0 module SHA matches the frozen baseline (`1a169f...b1b8`); OR=1 depth-off SHA matches the fixed-clone control (`f81316...9aa0`); depth-off ATE exactly matches the warehouse anchor at 0.8866927699066314 m. The corrected direct-coordinate, true-median, finite10 active run completed with 1,596 attempts, 806 lookup hits, 790 misses, 806 rows added, 794 applied, and 12 gate fallbacks. ATE is 0.41072327030321637 m, a 0.475969499603415 m improvement over the matching anchor. This is one warehouse diagnostic result only, not evidence of generalization. The 10% sigma remains assumed; no independent-error or shared-scale perturbation was run.

The earlier dense pilot produced 1.449443101 m ATE under the extra half-scale mapping. A coordinate-only intermediate build (0.419767713 m) was superseded after the exact continuity-median discrepancy was found; the final run includes both fixes. Its record is retained as `first_direct_only_unvalidated.json`.

## Artifacts

- `status.json`: final corrected run, identity hashes, counters, and ATE.
- `frame_query_audit.json`: source/runtime image-size handshake, native/half lookup comparison, and pre-update residuals.
- `direct_query_parity.json`: corrected C/Python lookup parity.
- `physical_toy.json`: known-point and independent Jacobian check.
- `gt_pose_track_proxy.json`: GT-pose triangulated track proxy and limitations.
- `run_corrected_warehouse.py`: isolated corrected build/run procedure.
- `builds/warehouse_dense_finite10/src/solution.c`: generated diagnostic C with native coordinates and true middle-two median.
- `runs/warehouse_dense_finite10-9e51b2bd/`: final local evaluator output.
