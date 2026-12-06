# Metric depth integration in snace_vsc

Production source is pinned at `13c4df32b41b6d6a3d94fc2cd2f05c120f2bd5ea`.
The packaged WASM SHA-256 is
`3f6ba021c3d89992d279606cdf6ad7980bb9535b6b9cf25109dadaa0864714ae`.
The published controls are 0.407 m ATE and 3.93M peak fuel locally, and
0.391 m and 3.83M on the hidden server. Record the actual local manifest and
label any substitute suite explicitly.

| Workstream | Directory | First milestone |
| --- | --- | --- |
| Baseline and track audit | `baseline/` | Pin the local manifest, reproduce the control, and check depth-off trajectory parity |
| Depth provider and diagnostics | `provider/` | Exact and CNN maps by exposure timestamp, verified optical-axis Z and calibration, track-level error diagnostics |
| Tightly coupled update | `update/` | Finite-difference and gauge checks, then exact-depth screening of seeding and augmented track constraints |

Run heavy rendering, inference, and evaluation on the shared workstation as
bounded scripts with logs and PID/status records. Reuse local episodes and
stream from HF when needed. The shared local dataset cap is 600 GB.
Keep the production build intact. The held-out split is reserved for
confirmation and the hidden evaluator is outside this work.

## Evidence ledger

- The production journal already reports 0.313 m with simulated 10% per-feature
  depth noise and 0.336 m with 15% feature noise and 10% per-image scale noise,
  against 0.407 m on its 24-flight set. Recover the implementation if available.
  These are published controls for prioritization, with real CNN transfer still open.
- Previous host-injected relative-translation cadence tests did not establish
  a robust gain. This round applies depth within the production track update.
- Standalone scalar depth inference costs 7,503,044,472 WASM fuel per call.
  Host-injected accuracy and filter fuel are reported separately from this cost.

Advance from matched exact-depth screening to cached CNN playback, then confirm
surviving configurations on the full 24-flight manifest. Keep per-flight
ATE, scene labels, and mean and peak fuel. If exact and CNN results diverge,
separate local feature noise from persistent common scale error before
optimizing inference or training another network.
