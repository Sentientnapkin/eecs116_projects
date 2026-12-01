# Translation model size evaluation watcher

This namespace evaluates the 512-flight model and then the full-corpus model without altering the existing 96-flight outputs. `evaluation_config.json` records each checkpoint/status/data source explicitly. The detached watcher waits for `training_complete` at epoch 200, pins the exact best-checkpoint bytes by SHA-256, and processes models sequentially on CPU with at most two threads and one fusion evaluator worker. It has a 48-hour wait bound per model and up to three bounded evaluation retries.

For each model, `prepare_records.py` freezes exactly the original pilot VAL24 IDs from that model's validation manifest and the separate frozen CAL24 IDs. For the full-corpus model, this explicitly selects 24 records out of VAL749; the remaining 725 never enter the evaluation. `predict_model.py` reads only causal input keys from each NPZ, runs the model on CPU, and records exact raw frame pairs, timestamps, and input hashes. Targets are opened by `score_and_calibrate.py` only after each prediction artifact has been written.

The original24 report recomputes K5/K10 endpoint errors, bias, residual correlation, per-flight metrics, and temporal correlation. The CAL24 report fits model-specific K10 residual bias/covariance on CAL24 only. Those fits are recorded separately and are not applied to the fixed-sigma fusion arm. The original24 frame/hash gate checks that all 11,448 causal inputs match the 96-model artifact exactly.

Each model then runs the same three-flight local cached-prediction fusion diagnostic used for the 96 model, with sigma 0.35 m, unchanged clone/update policy, and raw predictions. It gates 119 exact `(k-10,k)` pairs and zero skips per flight, compares the same-policy no-measurement control with the 96 result, and records complete backend trajectories. WASM fuel covers only the local filter; neural inference is precomputed and excluded. This remains a local comparison, not a deployable neural WASM model.

The watcher checks the shared 600 GB capacity gate and rejects evaluation artifacts over 1 GB. It uses no GPU, server, or TEST745 data. Start it with:

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage2_translation_512_evaluation/launch_watcher.py
```

## 512 result and fusion repair

The 512 evaluation completed on the frozen original24. Over the same 5,712 K10 pairs, raw mean endpoint error was **0.18651 m** for 512 versus **0.25405 m** for 96; medians were 0.15252 m and 0.21066 m, respectively. These are pooled raw errors, with no calibration correction.

| Matched flight | Same-policy control ATE (m) | 96 cached ATE (m) | 512 cached ATE (m) |
| --- | ---: | ---: | ---: |
| Forest `s3v3va-fo-9300553` | 0.65253 | 0.65702 | 0.67163 |
| Room `s3v3va-ro-9300205` | 0.36781 | 0.32490 | 0.34252 |
| Warehouse `s3v3va-wa-h9500095` | 0.32948 | 0.62021 | 0.48131 |

These are local cached-prediction diagnostics at sigma 0.35 m, with the same clone policy; each arm recorded 119 exact events and no skips, and all three controls matched the 96 run exactly. Better aggregate raw error did not translate to uniformly better ATE in these three flights. Neural inference is excluded from the WASM evaluation; no TEST745 or server submission was used. Full precision and per-flight deltas are in `artifacts/cross_model_comparison.json`.

The earlier attempts failed because the scaling exporter uses `stage2-scaling-causal-predictions-v1` while the harness accepts `causal-finite-relative-translation-v1`. `convert_for_fusion.py` produces a separate compatible artifact only after validating the finished checkpoint and records hashes, all 11,448 unique input pairs and hashes against the 96 reference, row semantics and finite displacement vectors, 477 pairs per flight, and the exact 119-pair K10 schedule. The original predictions and 96 artifacts are unchanged. `resume_512_fusion.py` reruns only the failed fusion stage, or finalizes an already complete run after checking its status, policy, pairs and control ATE. Artifact-size accounting excludes archive symlinks, whose targets are outside this namespace. The watcher status preserves its original failed attempts; the completed result is recorded in `artifacts/512/evaluation_receipt.json`.
