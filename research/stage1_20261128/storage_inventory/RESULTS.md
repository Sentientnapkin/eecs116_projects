# Stage-1 storage inventory

The bounded inventory completed for the explicit roots in `accounting_manifest.json`. At scan close, it counted **597,464,907,776 allocated bytes** across all roots and **1,944,796 unique files**, with no stat errors. This is a mixed occupancy figure that includes experiment outputs and weights. It is not dataset-only usage and should not be compared directly with the dataset cap.

Applying the documented path rules, dataset and supervision paths account for 141,707,329,536 bytes, cache and temporary paths for 140,934,373,376 bytes, and unknown paths for 50,742,157,312 bytes. The unknown category is included conservatively. Recognizable experiment outputs and weights account for another 264,081,047,552 bytes and are excluded from the dataset capacity estimate. The resulting conservative capacity-accounted upper bound is **333,383,860,224 bytes (333.4 GB decimal)** against the **600,000,000,000-byte** dataset cap. This includes all cache/temp bytes and unknown paths, so it intentionally overstates dataset occupancy. The estimate relies on path classification; output/build/eval-named paths are treated as non-dataset artifacts.

The inventory covered private and active output directories within the selected roots, including `gen/raw-testv2-private`, gen3 research/eval/output trees, and temporary job outputs. No file contents, credentials, or tokens were read. Symlinks were not followed. Hardlinks were deduplicated globally by device and inode. No files were deleted or changed and no data was downloaded.

## Capacity gate

The audit receipt and `infrastructure_status.json` now publish the 333,383,860,224-byte conservative upper bound as complete. The gate retains its existing reservations database and 20,000,000,000-byte headroom. The read-only check returned `OK: occupied=333383860224 reserved=0 cap=600000000000 safety_headroom=20000000000`. No reservation was created or released during this inventory. The audit snapshot should be refreshed before reserving if roots have changed materially.

## Cache review candidates

These are review candidates only; nothing was removed. Preserve raw source data and private experiment outputs. Temporary/cache candidates require ownership/lifecycle checks and backup verification before any later eviction: `/data/backups/rganapa/Sebastian/tmp/claude-1000/-data-backups-rganapa-Sebastian-eecs116-projects` (20.8 GB), `/data/backups/rganapa/Sebastian/tmp/odometry-openvins/env` (4.4 GB), and `/data/backups/rganapa/Sebastian/tmp/odometry-openvins/conda-cache` (2.7 GB). Renderer dependency caches under `tmp/stlong_optix/.dependencies` and `tmp/stlearn_optix/.dependencies` are about 1.1 GB each. The various `tmp/stlearn_spool/viobench-sim-*` trees are generated spool outputs; verify job completion and backup before considering cleanup. The `claude-1000` subtree may contain live private work, so identify its owner and confirm backup before treating it as evictable.

## Reproduction and resume

Run:

```sh
python research/stage1_20261128/storage_inventory/inventory.py
```

The script resumes from `inventory.sqlite`, reports progress in `status.json`, and writes its log to `inventory.log` when launched under `nohup`. The current checkpoint status is `complete`; rerun after material storage changes. Do not use filesystem free space as a substitute for the 600 GB user dataset cap.
