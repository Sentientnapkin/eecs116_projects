# Final metric-depth diagnostics: bounded development study

Depth remains disabled in production. The strongest tested association is a **depth-smoothness heuristic**, not a verified landmark oracle. It can substantially change outcomes, but it does not consistently repair regressions. A deliberately severe persistent exposure-level information cap also leaves both selected regressions. These results do not justify a new gate, training a depth model, or a confirmation cohort. All cases here were already used for development; neither the fresh-mesh cases nor the selected subset is a held-out confirmation.

## Reproducible factor decomposition

`decompose.py` whitens the rows and computes a rank-aware SVD of the bearing landmark Jacobian. Its left-null rows are the bearing-only constraint. When the depth landmark Jacobian lies in the row space of the bearing Jacobian, conditioning the depth row on the bearing fit gives one extra row, normalized by `sqrt(1 + a aᵀ)`. If the depth row observes a previously unobservable landmark direction, it increases landmark rank and contributes no extra state row. The threshold is `1e-10` relative to the largest singular value. The test compares information matrices, right-hand sides, posterior correction and posterior covariance against direct nullspace projection of the combined factor.

The instrumented production-derived module captured the first candidate depth factor per processing frame **before feature acceptance**, at the actual CNN closed-loop prior. The landmark is triangulated from bearings only, as in the original mode. Four flights yielded 155 candidates, all bearing rank three. Maximum absolute discrepancy in posterior correction was **1.74e-14**, and in posterior covariance **1.23e-14**. Information-matrix discrepancies were at most 3.93e-9 in whitened units; the rows can have large magnitudes. Another 160 synthetic rank 0–3 cases, including 60 where depth increased landmark rank, had maximum correction discrepancy 4.04e-14 and no rank classification failures. A constructed joint state/landmark gauge was annihilated to 1.82e-14. Synthetic tests do not prove the filter's physical gauges in flight.

Conditional NIS medians for the candidate factors were 0.058 (known warehouse regression), 1.488 (known forest gain), 0.462 (fresh warehouse regression), and 0.040 (fresh warehouse gain). Median incremental position corrections were respectively 0.0071, 0.0390, 0.0068 and 0.0041 m; velocity corrections 0.0036, 0.0178, 0.0095 and 0.0017 m/s. These are **single-factor hypothetical sequential updates on the same prior**, not the actual whole visual batch update, and include rejected candidates. They cannot establish whether the increment improves truth error or causes later outcomes. Detailed rows, including correction and covariance contraction, are in [factors.csv](factors.csv) and [factor_summary.json](factor_summary.json).

## Interior heuristic and exposure cap

The interior mask retains an exact midpoint raster pixel only if every pixel in its 3×3 neighborhood is valid and its log-depth range is below 0.10. This is a fixed conservative test; it cannot distinguish two nearby coplanar objects, establish visibility through the exposure, or prove that a blurred KLT track represents the selected surface. Invalidated measurements are omitted, so this is both a selection and measurement intervention. Mean eligible image area was 71%, 21%, 72% and 78% in the table order. All four are full 60 s closed-loop replays; source arms can subsequently select different tracks and pass different gates. The CNN, off and raster values are the frozen prior results; interior and cap use the same archives, timing, filter and CNN cache.

The cap keeps at most one **accepted depth-bearing factor per exposure clone** over all later batches, while retaining bearing-only features. It is persistent and never remarginalizes a shared scale per batch, but it is a coarse information budget, not an estimated shared-scale state or a cap per verified landmark. It also reduces nominal corrections as well as covariance contraction.

| Development case | Off ATE (m) | CNN | Midpoint raster | Interior raster | CNN exposure cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known warehouse 9300433, regression | 0.600 | 0.674 | 0.896 | 0.791 | 0.766 |
| Known forest 9300481, CNN gain | 0.731 | 0.409 | 1.103 | 0.598 | 0.695 |
| Fresh warehouse 711-07, regression | 0.285 | 0.421 | 0.560 | 0.267 | 0.479 |
| Fresh warehouse 712-10, CNN gain | 0.345 | 0.182 | 0.262 | 0.175 | 0.344 |

The interior result is consistent with association sensitivity on these cases, but selection and changed closed-loop history are alternative explanations. It is not evidence that a verified associated oracle would yield the same results. The cap fails to correct either CNN regression and removes most or all of the gain on the other two. This is evidence against this particular strong cap, not against all correlated models.

The existing accepted CNN row trace has 47–85 rows from 6–7 source exposure clones per known flight, with 9–16 accepted rows on the most-used exposure. No `(clone, anchor pixel)` pair recurred to 0.001 pixel precision in the recorded rows. This is a coordinate proxy, not a persistent landmark identifier; it establishes exposure sharing, not physical landmark reuse. See [reuse_summary.json](reuse_summary.json). Residual spatial/temporal correlation and per-landmark information were not established.

## Association capabilities and limits

The cached renderer exports sharp midpoint optical-axis depth only; it does not store hit triangle IDs, barycentrics or exposure-substep geometry. The installed Hyperlux Python camera interface exposes instance segmentation, normals, flow and flow status as well as depth, and its backend ray tracing contains hit geometry internally. These are potential inputs for an association study; the existing caches do not establish how they align to blurred KLT tracks. Instance identity alone would not prove the same triangle or material point. We did not implement multiview truth reprojection, visibility checks, or a stronger associated oracle. Ground truth was used only by the pre-existing replay scoring; neither the interior filter nor cap injects a truth pose or velocity into the estimator.

The requested matched-prior **source** comparison, truth-error alignment and future-horizon attribution, fixed-history and forced-acceptance replay, zero/sign-reversed/magnitude-matched multiseed innovations, separate covariance and nominal correction interventions, shared-scale state, and covariance consistency analysis were not completed. The decomposition checks the same captured factor against itself under equivalent algebra; it is not a forked comparison of CNN, raster and associated-oracle measurements. Bias truth was unavailable. No conclusion is claimed about those unrun tests or whether useful metric depth would survive a verified association model.

## Reproduce

From the repository root on the original workstation; the captures use the original WASI toolchain and episode archives. All outputs and experimental builds remain in this directory. `capture.py` and `cap.py` build temporary research WASM variants, not production binaries. The source `evaluate` helper uses result-file caching; remove the corresponding local `*_runs` directory if intentionally forcing a rerun.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
d=research/vsc_metric_depth/final_diagnostics
"$p" "$d/capture.py"
"$p" "$d/analyze.py"
"$p" "$d/interior.py"
"$p" "$d/cap.py"
"$p" "$d/reuse.py"
```

Receipts: [interior results](interior_results.json), [cap results](cap_results.json), [factor summary](factor_summary.json), [capture log](capture.log), [interior log](interior.log), [cap log](cap.log), and captured pre-projection matrices under `captures/`. Long runs were bounded with `timeout` and executed detached. Guest filter fuel in replay outputs excludes CNN, renderer and host processing.
