# Dense depth transport and estimator pilot

## Implemented transport

The warehouse map `s3v3va-wa-9300300_depth320.npz` was streamed from the existing compressed NPZ into a temporary raw float16 buffer in `/dev/shm` (184,320,000 bytes, shape 1200x240x320). The map's validity mask is all true. A WASM assembler object embeds the payload with `.incbin`; this avoids a large C initializer and keeps the temporary raw map out of persistent storage. The linked diagnostic module is 212,297,230 bytes. Its linker initial memory is 256 MiB and maximum memory is 2 GiB. The raw temporary was removed after execution.

The C lookup uses the per-observation reference frame, maps 640x480 pixels to 320x240 pixel centers, decodes little-endian float16, requires four finite positive corners, rejects neighborhoods with spread above `max(3 cm, 1% of the four-point median)`, and bilinearly interpolates. Invalid values are rejected by the decoder, so the same path also supports invalid-inf encoding for maps that need it. The covariance-aware QR estimator row and separate 10% depth sigma remain from the prior private source.

## Query verification

`verify_c_queries.py` compares a native C implementation of the lookup with `dense_depth/query_dense_depth.py` over 10,000 seeded random pixels, 8,811 baseline trace observations, and 9,379 observations from an actual changed-trajectory run. Classifications and values matched exactly (max absolute and relative value error 0). Changed-trajectory counts were 6,043 hits, 3,336 discontinuity rejects, and zero invalid/bounds results.

The assembler `.incbin` syntax was first compiled against a 10-byte control file. The full object compiled and linked successfully after setting the diagnostic module's initial memory to 256 MiB.

## Estimator pilot and identity gates

The storage capacity gate passed at 333,383,860,224 known occupied bytes, 600,000,000,000 cap, zero reservations, and 20,000,000,000 headroom.

Before evaluating depth, the OR0 compile-out WASM hash matched the frozen baseline exactly (`1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`). The OR1 depth-off hash matched the fixed-clone control exactly (`f8131669518475085cb72bf185b83a405810eed66e244950f6fd56f0773f9aa0`), and its same-episode ATE matched the anchor exactly at 0.8866927699066314 m.

One finite-10% warehouse estimator run completed on the same `s3v3va-wa-9300300` episode. It queried dense depth 1,603 times, got 1,050 hits, missed 553 discontinuity/bounds lookups, attempted 1,050 rows, applied 889, and fell back after gate rejection 161 times. ATE was 1.449443101474909 m, +0.5627503315682776 m from the matching anchor. This is a real integrated dense-transport estimator result and it regresses on this episode; it does not establish that renderer depth is intrinsically harmful. No noise/scale arms, additional flights, upload/deploy, production edits, hidden evaluation, or baseline changes were made.

## Artifacts

- `run_pilot.py`: detached build, parity gates, and estimator pilot.
- `depth_query_check.c` and `verify_c_queries.py`: native C/Python query comparison.
- `query_parity.json`: machine-readable query parity counts and zero error.
- `status.json`: transport, hashes, ATE, counters, and detached process record.
- `pilot_retry.log`: build and evaluator output.
- `builds/warehouse_dense_finite10/solution.wasm`: diagnostic-only local module; never uploaded or deployed.
