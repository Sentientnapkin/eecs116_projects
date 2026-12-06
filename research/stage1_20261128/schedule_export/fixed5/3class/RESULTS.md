# Stage 1 fixed-five 0/4-frame matched translation replay

## Frozen design and coverage

The earlier adaptive-backend schedule failed coverage and remains archived separately. This follow-up uses the validated fixed-five clone backend (`AN_ACE=1 AN_DTH=0 AN_CEF=5`) for the no-oracle control, exporter, and both replay arms. The fixed schedule is raw pairs `(k-10,k)` for `k=10,20,...,1190`, with delivery at raw frame `k+delay`. The zero-noise factor uses the EKF assumed standard deviation of 2 mm. Ground truth is queried only at generation after both endpoints resolve to retained clones. Delivery checks exact clone IDs and exact raw-frame mappings.

The three cached episodes cover forest, room, and warehouse. Control/export ATEs match exactly in all three, and the control exporter retained all 119 scheduled pairs per episode. The frozen three-episode schedule SHA-256 is `2ccfa76fa8c604af0bf3d57f871226789a2bbdaa0dad2d3ef4c293066e24ca45.

| Class | Episode | Fixed-five control | 0-frame | 4-frame | d4 − d0 |
|---|---|---:|---:|---:|---:|
| Forest | s3v3va-fo-9300457 | 0.401087 | 0.089399 | 0.131175 | +0.041776 |
| Room | s3v3va-ro-9300005 | 0.263682 | 0.320948 | 0.151175 | -0.169773 |
| Warehouse | s3v3va-wa-9300305 | 0.631449 | 0.152388 | 0.228640 | +0.076253 |

Mean ATE across these three episodes: 0-frame `0.187578`, 4-frame `0.170330`. Mean paired d4−d0 is `-0.017248` m.

All 119 scheduled pairs were generated and applied in both delays in all three episodes. There were zero generation misses, exact-ID delivery drops, and pending events; event accounting closed, and every due frame and endpoint raw-frame identity matched. This permits a paired diagnostic comparison for this three-episode pilot. Three episodes are not an efficacy screen or generalization claim.

## Provenance and limits

No data were downloaded; the cached local ZIPs were used. At most two evaluation workers ran. No training, holdout evaluation, hidden evaluation, or production changes were used. Full per-event logs, source/wasm hashes, compile flags, per-episode ATEs, and exact coverage checks are in `status.json`.
