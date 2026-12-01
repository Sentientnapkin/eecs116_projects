# Relative translation delivery cadence diagnostic

This bounded cached-fusion replay varies only when a K10 translation is delivered. K10 remains an exact 10-frame (0.5 s) displacement. Clone policy is fixed at `AN_ACE=0`, `CLONE_EVERY=10`, `MAX_CLONES=8`; covariance remains the existing heuristic `sigma=0.35 m`. The learned K10 predictions and explicit target-only local-oracle labels are immutable cached artifacts. No neural inference is run in this experiment, and the local oracle arm is marked ineligible for inference/deployment.

Run/resume with:

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -u research/translation_frequency_round3/run.py
```

The runner writes one completed arm at a time to `results.json`; completed arms are skipped on resume. `status.json` is a compact progress marker and `driver.stdout`/`run.log` capture launch output. It runs one worker at a time. A 1 GB shared capacity-gate reservation was used for the run and released after completion.

## Results

ATE and paired change are in metres. The mean is an equal-weight average of the three frozen flights (forest, room, warehouse), not a broad validation estimate. Positive paired change means worse ATE than the same-policy no-measurement control.

| Delivery interval | K10 deliveries per flight | Learned mean ATE | Learned mean paired change | GT sigma .35 mean ATE | GT sigma .35 mean paired change |
|---|---:|---:|---:|---:|---:|
| 0.5 s reference | 119 | 0.5340 | +0.0841 | 0.5321 | +0.0821 |
| 1.0 s | 59 | 0.5473 | +0.0974 | 0.4935 | +0.0435 |
| 2.0 s | 29 | 0.4796 | +0.0297 | 0.5455 | +0.0955 |

Learned per-flight paired changes, forest / room / warehouse: 0.5 s `+0.0045 / -0.0429 / +0.2907`; 1.0 s `+0.1872 / -0.0066 / +0.1116`; 2.0 s `-0.0349 / +0.0249 / +0.0992`. The 2.0 s schedule reduces the equal-weight mean harm versus the 0.5 s schedule, mainly by reducing the warehouse penalty. The effect is not monotonic by flight: 1.0 s worsens the mean, and GT sigma .35 also varies non-monotonically. At 2.0 s the learned arm remains above the no-measurement mean control (about 0.4499 m), so this is evidence of a cadence effect, not a fix for correlated translation errors.

At 1.0 s each flight had exactly the scheduled pairs `(k-10,k)` for `k=20,40,...,1180` (59), 60 explicitly recorded skipped-by-schedule K10 opportunities, and zero missing deliveries. At 2.0 s pairs were `k=40,80,...,1160` (29), with 90 schedule skips and zero missing deliveries. Learned and GT final event lists were pairwise identical. The 0.5 s reference controls separately verified all 119 scheduled event logs with 119 disabled measurement updates, zero schedule skips, and zero missing deliveries. Thus an omitted-by-schedule event is not conflated with a failed exact-frame delivery.

## Gates and limits

- Exact cached `(k-10,k)` K10 rows only; no nearest-pair fallback. The backend must find the exact older clone. Any missing measurement delivery fails the arm.
- Schedule events and schedule skips are each checked against their full expected pair lists; learned and local-oracle event lists must match.
- Every trajectory must complete with no filled samples. One WASM worker is used for each score; neural inference is not included in filter/fuel accounting.
- No covariance fitting, validation selection, reset-policy changes, GPU work, test-set work, server run, or live-model/artifact edits are performed.
- The three flights are a small diagnostic subset. Temporal correlation remains material (prior calibration measured about 0.47–0.59 residual component correlation), and reducing update cadence does not decorrelate the K10 errors or establish deployment performance.

Machine-readable arm scores, all exact event pairs, source hashes, and score/log paths are in `results.json`.
