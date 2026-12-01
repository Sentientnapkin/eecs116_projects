# Fixed-five translation schedule pilot

## Warehouse schedule gate

The fixed-five backend (`AN_ACE=1 AN_DTH=0 AN_CEF=5`) was used for the no-oracle control, schedule exporter, and both replay arms. The predeclared schedule was raw-frame pairs `(k-10,k)` for `k=10,20,...,1190`, yielding 119 pairs. The 2 mm EKF assumed standard deviation was retained with zero injected measurement noise. Ground truth was queried only at generation after both exact raw-frame endpoints resolved. Delivery required the generation-time clone IDs and exact raw-frame mappings.

The fixed-five control and exporter produced exactly equal warehouse ATE (`0.6314486323`). All 119 rows were retained at baseline schedule export. Both replay arms generated and applied all 119 rows, with no generation misses, delivery drops, or pending events. Exact event accounting, exact endpoint pairs, and due raw frames passed.

| Arm | Warehouse ATE | Applied pairs |
|---|---:|---:|
| Fixed-five no-oracle control | 0.6314486323 | — |
| 0-frame replay | 0.1523877154 | 119/119 |
| 4-frame replay | 0.2286402314 | 119/119 |

This single warehouse result is a matched diagnostic pilot, not a general efficacy claim. The three-class follow-up in `3class/RESULTS.md` also passed the same exact-pair coverage gate.

## Provenance

The immutable original `snace6e1` baseline remains a separate reference. The adaptive-backend schedule failure is retained in the parent `status.json`; these fixed-five results do not overwrite it. The fixed-five schedule SHA-256 is recorded in `FROZEN_RECEIPT.json`. Detailed source and wasm hashes, compile flags, per-event records, and score receipts are in `status.json`.
