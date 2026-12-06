# Matched translation delay comparison

## Status: schedule gate not run

This directory is reserved for the matched follow-up. No new evaluation arms have been run. The prior translation-delay pilot is a single-warehouse feasibility result only; its per-arm clone-add events diverge and cannot be treated as paired evidence.

## Frozen design decision

The follow-up must use one event schedule produced from the immutable `snace6e1` baseline before intervention evaluation. Each row must specify the generation raw frame and both endpoint raw frames. Every arm receives those exact scheduled rows. An arm may generate/apply a row only when both endpoint raw frames map to retained filter clones at generation and the exact clone IDs remain at delivery. Missing generation endpoints, marginalized delivery endpoints, and due-after-episode rows are separate outcomes. No nearest-age substitution or arm-specific event creation is permitted. The primary paired ATE comparison is restricted to rows (episode × scheduled endpoint pair) present in every compared arm; missing coverage by arm and common-pair count must be reported before any ATE interpretation.

The first implementation gate is to instrument a copy of the immutable baseline to export its clone raw-frame schedule with `OR=1` and all translation intervention defines off. Verify byte identity of the inert control against the immutable baseline. Freeze the resulting schedule and its hash before building any intervention arm. Do not derive the schedule from an intervention arm.

## Treatment arms

Keep the original `snace6e1` baseline as a separate reference. Any changed clone cadence requires the same cadence change in a named matched control and every treatment arm, and must be labeled as a new backend. The minimal comparison should isolate: no injected noise, white relative noise at 5%, and AR(1) relative noise at the same marginal sigma and a single predeclared tau. A persistent 10% episode scale is a separate treatment dimension and must not be mixed into the primary delay contrast. Record generated covariance and EKF-assumed covariance separately. Do not carry the previous 16-arm mixture forward.

## Required gates before ATE comparison

- Source input, generated source, compile flags, and wasm hashes recorded; `OR=0` output byte-identical to the frozen baseline.
- Finite-difference translation Jacobian check retained (previous max error: `6.626663662245846e-10`).
- Schedule file hash frozen before treatment builds; all arms use identical schedule rows and raw-frame pair IDs.
- For every event: generation is causal, GT is queried only at generation, due frame is exact, and delivery uses exact endpoint IDs plus exact raw-frame checks.
- Every scheduled row accounted as generated/applied, unavailable at generation, dropped for unavailable delivery endpoint, or pending at episode end; no overflow.
- Exact paired-coverage report and counts produced before paired ATE; reject paired claim if coverage differs.
- Storage gate checked before writing; reuse cached ZIPs, no RGB downloads; at most two workers.

## Reproduction

No runnable follow-up command is published yet. It would be misleading to start a multi-flight screen before the baseline schedule exporter and shared-pair audit exist. The prior pilot reproduction remains in `../translation_delay/` and is not a matched comparison.
