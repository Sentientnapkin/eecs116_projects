# Causal finite relative translation adapter

This standalone namespace consumes the frozen `gyro_spatial` model checkpoint and exports body-frame relative translations for the frozen 24-flight VAL set. `predict_val.py` reads only endpoint pixels, calibration, IMU prefix/summary, exact endpoint timestamps, duration, and frame indices from each NPZ. It does not decompress or access label or pose arrays.

The input image pair is canonicalized to the full trainer's 64x48, five-plane tensor (older image, gyro-derotated newer image, validity mask, normalized x ray, normalized y ray) plus the same 19 normalized auxiliary values. `test_adapter.py` checks exact channel parity against `training.make_batch`, while its label replacement/guard tests cover the label-blind input constructor.

Raw backend frame indices are `5 * cache_image_index`; they are stored separately from cache indices. The adapter requires `(raw_b - raw_a) == horizon_frames` and valid increasing endpoint timestamps. It rejects malformed intervals; the VAL exporter omits intervals that do not satisfy exact K5/K10 stride and records the exact emitted frame-pair IDs and input hash for each prediction. No nearest-neighbor substitution is used.

`fusion_adapter` and `propagate_local_state` are local diagnostic helpers. Their default isotropic 0.35 m sigma is an uncalibrated initial heuristic. Propagation is relative dead reckoning only; it does not provide a globally consistent estimate. The prediction artifact embeds a SHA-256 of the checkpoint and an SHA-256 over each row's causal input.

Run synthetic gates:

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage2_translation_adapter/test_adapter.py
```

`watch_and_predict.sh` is an unattended, bounded (6 hour) CPU-only watcher for the intermediate trainer checkpoint. It limits BLAS/OpenMP to two threads and records state in `artifacts/watcher_status.json`.

`fusion_harness.py` is a namespaced WASM filter diagnostic. It patches a private copy of the fixed-schedule relative-translation source so the fusion update uses per-flight cached K10 predictions in the older body frame. The GT oracle table, oracle pose/tilt/velocity updates, and GT feature callback are removed from this compiled branch. Each selected flight must have all 119 exact `(k-10,k)` pairs for `k=10,20,...,1190`; missing clones or predictions fail the run. The 0.35 m sigma is fixed as an explicit heuristic. It compares a same-policy no-measurement control with the cached translation arm for one frozen VAL flight in each class, using one CPU worker. WASM fuel covers the backend filter only and excludes model inference. The harness is a local cached-prediction diagnostic, not a deployable learned WASM model.

`watch_local_fusion.sh` is also bounded (8 hours) and detached; it runs only after the 200-epoch best checkpoint prediction export has a matching SHA-256. A synthetic-only smoke test of the harness can be run explicitly with `--synthetic-smoke --flight ...`; those random-model scores are not model results.

## Selected-flight audits

`audit_selected_k10.py` compares the final model's K10 predictions with label-only `label_gt_body_displacement_m` on the same three frozen VAL flights used by the local backend diagnostic. It verifies exact raw frame indices and timestamps before calculating per-axis bias/error, magnitude bias, direction angle, and adjacent-window residual correlations. The report is `artifacts/prediction_residual_audit.json`; it is descriptive only and performs no correction or fitting.

`build_local_oracle_labels.py` writes a separate `artifacts/local_oracle/gt_k10_labels.json` with 119 exact `(k-10,k)` GT target rows per selected flight. It reads GT target arrays only as an offline diagnostic source and marks the artifact `inference_eligible=false` and `deployment_eligible=false`. `run_oracle_controls.sh` explicitly passes that artifact through `--local-oracle-label-artifact` to the local C diagnostic at sigma 0.35 m and 0.02 m. Its results are stored separately in `artifacts/local_oracle/oracle_control_summary.json`; they are not model predictions.
