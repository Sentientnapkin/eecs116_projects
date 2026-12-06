# Stage 1 scene and leakage audit

## Scope and frozen evaluation policy

This audit used identifiers and manifest metadata only. It did not inspect RGB, decode video, download archives, train/evaluate a model, or inspect the protected stage 3 TEST745 set. The governing stage 1 policy keeps the 24 screen and 24 confirmation episodes frozen and describes them as episode-disjoint while warning that they share scenes. No manifest was changed.

## Membership findings

| Set | Episodes/flights | Exact overlap with trainall4 (9,682 IDs) |
|---|---:|---:|
| Frozen screen | 24 | 0 |
| Frozen confirmation | 24 | 0 |
| Screen vs confirmation | 0 shared IDs | — |
| twin24 | 24 | 23 |
| twin120 | 120 | 103 |

The frozen screen/confirmation manifests are ID-disjoint from each other and from the supplied `trainall4.txt`. This establishes flight-level membership only. The episode manifests have class labels (`forest`, `room`, `warehouse`) but no scene keys. Class is not scene identity, so the policy's scene overlap warning remains unresolved and the 48-episode evaluation cannot be described as unseen-scene evaluation.

The twin sets are server-proxy diagnostics, not generalization tests: 23/24 twin24 flights and 103/120 twin120 flights exactly match entries in `trainall4.txt`. The twin documentation also characterizes them as nearest-flight matches. They are not suitable evidence of scene-held-out performance.

## Scene identity and supplemental cohort

No local metadata source inspected by this bounded audit established a scene key, mesh, spawn seed, or scene configuration for these cohorts. The referenced smallnet `netv2lists` validation path is absent, so its stated 749-row validation cohort could not be audited. We therefore cannot identify a verified scene-held-out validation cohort. `candidate_scene_heldout.json` is intentionally empty (zero candidates / zero coverage); it was not selected by ATE or model outcome. Do not infer scene novelty from distinct flight IDs, class labels, or `s3v3va`/`s3v3tr` filename prefixes.

## Provenance and reproducibility

`audit.py` reads only these small files: `trainall4.txt`, `screen_manifest.json`, `confirm_manifest.json`, `twin24.txt`, and `twin120.txt`. It records SHA-256 membership receipts in `membership_receipts.json`. It does not follow manifest `source` paths into archives. Run with `python research/stage1_20261128/scene_audit/audit.py` from the workspace root.

Input SHA-256 values and complete exact train-overlap ID lists are recorded in `membership_receipts.json`. The audit's identity limitation is explicit: zero scene keys were verifiable, which is not evidence that the true overlap is zero. Protected TEST745 remains uninspected and excluded.
