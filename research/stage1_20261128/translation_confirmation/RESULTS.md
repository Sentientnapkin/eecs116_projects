# Stage 1 relative-translation independent confirmation

The bounded, resumable confirmation run is launched separately on the frozen 24-flight `confirm_manifest.json`. See `status.json` for process state, provenance, report-completion and diagnostics gates, and results. This is zero-latency diagnostic ground-truth evaluation with `OR_RT_EV=10`, `OR_RT_SPAN=10`, and `sigma = relative scale × displacement + 2 mm` per axis.

The baseline is evaluated on the confirmation archives from the immutable OR=0 WASM; the cached screen baseline is not reused. The control must match baseline ATE exactly on all 24 flights. All reports must complete with no lookup misses, filled states, or failures, and each arm must pass per-flight attempt, acceptance, bad-clone-map, and age-bin gates before summaries are written.

The confirmation flights are episode-disjoint from the screen but share scenes, so the result is not evidence of unseen-environment generalization. Scene-clustered intervals account for the evaluator scene identity. Generic classes (forest, room, warehouse) are manifest labels, not exact mesh identities.
