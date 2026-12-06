# Stage-2 depth supervision data gate

## One-flight TRAIN renderer smoke: passed

`prepare_depth.py --limit 1` completed on GPU 5 under the standalone supervisor
(`run_prepare.py`, PID 2746714). It rendered only `s3v3tr-fo-9308700`, at 20
preselected phase-0 cache indices `[10, 21, 33, 44, 56, 67, 79, 90, 102, 113,
125, 136, 148, 159, 171, 182, 194, 205, 217, 229]`. These correspond exactly
to source camera rows `5 * cache_index`. Input images were copied from the
existing TRAIN cache, at 128x96 grayscale; no RGB was regenerated. The renderer
produced only sharp mid-exposure depth labels at matching timestamps.

TRAIN metadata came from a metadata-only HF ZIP range read (2,504,643 bytes;
archive SHA-256 matched the roster and HF LFS metadata). Renderer intrinsics
matched cached K: `fx=41.897001 px`; the independent renderer focal check was
`41.896999 px`. The output is 20x96x128 float16 metric optical-axis Z, a valid
mask, a 4-neighbor discontinuity/boundary flag, K, camera-to-world poses, and
midpoint timestamps. Invalid values are encoded as zero with `valid=false`.
Float16 quantization absolute error was at most 0.03098 m (p99 0.01288 m).

This is a sharp geometric label paired with the original cached RGB, which is
grayscale derived from blurred RGB. That timing/modality difference is retained
in the receipt and must be considered in any later model design.

## Initial membership / asset audit: failed, preserved as v1

The deterministic membership manifest has 32 TRAIN and 8 VAL flights, with 48
frozen screen/confirmation IDs excluded. TEST745 was not opened. The first
manifest selection was based on roster flight membership and display scene
names; it did not establish scene independence.

`audit_scene_membership.py` then joined all 40 flights to their episode scene
assets without reading RGB or invoking the renderer. It fetched 80,272,425 bytes
of TRAIN metadata ZIP ranges (each archive capped at 8 MB; total capped at 128
MB) and read VAL metadata from already-local ZIPs. The resulting exact asset
keys show 32 TRAIN assets, only 5 distinct VAL assets, and 2 assets shared
between TRAIN and VAL. Three selected forest VAL flights share one asset; two
warehouse VAL flights share another. Therefore this 32/8 manifest is **not** a
valid asset-disjoint train/validation split and must not support unseen-scene
claims. The asset identities use local geometry SHA-256 where available, or an
opaque `conta` asset ID; roster display labels are retained only as metadata.

`manifest_v1_flight_only.json` preserves this original flight-only selection.

## Repaired asset split and bounded render batch: passed

The VAL candidate scan covered 227 non-protected flights with both a local ZIP
and an existing cache shard. It joined only episode metadata from those local
ZIPs. Of those, 63 flights reused a TRAIN asset. The remaining pool had 33
unique assets: 2 forest, 29 room, and 2 warehouse. The maximum asset-disjoint
VAL cohort is eight flights with class counts 2 forest / 4 room / 2 warehouse.
The 2/4/2 mix is a property of available unique assets; no flight-count quota was
filled by reusing an asset.

`manifest_v2.json` selects eight unique VAL assets disjoint from all 32 TRAIN
assets. Its full membership/key basis is in `split_repair_audit.json`. Frozen
screen/confirmation IDs remain excluded; TEST745 remains unopened. The asset
audit is exact for local GLB and cached conta file content hashes, and preserves
opaque conta IDs when a local content file is unavailable.

The GPU-5 batch completed under the shared lock and capacity gate with a
512,000,000-byte reservation that was released after completion. It materialized
six TRAIN labels (2 per class) and three VAL labels (1 per class), each at 20
preselected cached frame indices. Five TRAIN flights were newly rendered in
the batch; the sixth (`s3v3tr-fo-9308700`) reused the verified one-flight smoke
output. Three VAL assets were rendered from the new disjoint cohort. All labels
passed cached-K versus resized-metadata-K comparison, renderer focal check,
shape, mask, midpoint-time, and source-image-index checks. Every label file SHA
matched its receipt. TRAIN metadata ranges for the batch totaled 12,501,944
bytes; VAL metadata came from local ZIPs, with zero HF ranges.

| Split | Flight | Class | Valid depth fraction |
|---|---|---|---:|
| TRAIN | `s3v3tr-fo-9308707` | forest | 0.9274 |
| TRAIN | `s3v3tr-fo-9308700` | forest | 0.9248 |
| TRAIN | `s3v3tr-ro-9301288` | room | 1.0000 |
| TRAIN | `s3v3tr-ro-9301230` | room | 1.0000 |
| TRAIN | `s3v3tr-wa-9306200` | warehouse | 1.0000 |
| TRAIN | `s3v3tr-wa-9306205` | warehouse | 1.0000 |
| VAL | `s3v3va-fo-9300479` | forest | 0.9761 |
| VAL | `s3v3va-ro-9300009` | room | 1.0000 |
| VAL | `s3v3va-wa-9300313` | warehouse | 1.0000 |

Across these receipts, maximum renderer focal error versus metadata/cached K
was `5.99e-6 px`; depth valid fraction ranged from 0.9248 to 1.0. Maximum
float16 absolute quantization error was `0.03098 m`; per-flight values are in
`batch_results.json`.

The same modality caveat remains: cached inputs are grayscale derived from
blurred RGB while depth is sharp at mid-exposure. Renderer RGB was not used as
an input. No full CNN training was launched.

## Files and reproducibility

- `prepare_depth.py`: bounded resumable renderer pipeline; default render limit
  is one TRAIN flight.
- `run_prepare.py`: GPU-5 lock/capacity-gated supervisor used for the smoke.
- `manifest_v1_flight_only.json`: preserved original, non-asset-disjoint split.
- `manifest_v2.json`: repaired 32 TRAIN / 8 unique asset-disjoint VAL manifest.
- `split_repair_audit.json`: candidate counts and canonical asset keys.
- `out/s3v3tr-fo-9308700.npz` and `.json`: one-flight RGB/depth labels and receipt.
- `scene_membership_audit.json`: original v1 asset overlap evidence.
- `batch_train_status.json`, `batch_val_status.json`: complete bounded batch state.
- `batch_results.json`: per-flight valid fraction, K check, quantization, and totals.
- `batch_launcher_status.json`, `batch_render.log`: supervisor and renderer log.
- `status.json`, `launcher_status.json`, `prepare.log`: initial smoke state/log.

Reproduce the one-flight smoke with the standalone GPU-5 supervisor:

```sh
python research/stage2_depth_data/run_prepare.py
```

Reproduce the bounded 6 TRAIN + 3 VAL batch with the GPU-5 lock and capacity
reservation:

```sh
/data/backups/rganapa/Sebastian/venv-teacher/bin/python \
  research/stage2_depth_data/run_batch.py
```

Reproduce the metadata-only asset audit (no GPU):

```sh
HF_HOME=/data/backups/rganapa/Sebastian/hf \
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python \
  research/stage2_depth_data/audit_scene_membership.py
```

The 512 MB render-batch reservation has been released. The older 100 MB Stage-2
artifact reservation and concurrent 80 GB translation-pipeline reservation
remain recorded by the shared capacity gate. No full CNN training was started.
