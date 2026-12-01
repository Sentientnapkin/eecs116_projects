# Corrected depth24 noise diagnostic

Status: complete. This is a bounded one-flight-per-class diagnostic on the existing corrected full-map depth assets. It used no downloads, submission evaluator, hidden test, or changes to baseline/source data. Each active arm kept the estimator's `DEPTH_SIGMA_FRAC=0.10` and minimum sigma unchanged. The no-noise arm had to reproduce the existing corrected-depth24 active ATE within `1e-9`; all three exact replay checks passed, with identical Wasm SHA-256 values.

| Flight | Class | Perfect depth | Independent 10% per accepted depth query | Shared scale +10% | Shared scale −10% |
|---|---|---:|---:|---:|---:|
| 9300005 | Room | 0.225021 | 0.219582 | 0.242087 | 0.240390 |
| 9300305 | Warehouse | 0.355736 | 0.482260 | 0.852321 | 0.693140 |
| 9300457 | Forest | 0.339652 | 0.588767 | 0.433526 | 0.829787 |

ATE values are meters. The three-flight mean changed from 0.306803 m with perfect depth to 0.430203 m with independent noise, 0.509311 m with +10% shared scale, and 0.587773 m with −10% shared scale. The room's one-seed independent-noise run improved slightly, while warehouse and forest worsened. A single persistent scale error had a much larger, direction-sensitive effect in the latter classes. These results distinguish error structure on these three flights; they do not estimate a general effect or optimal covariance.

The IID arm applies seeded Gaussian `0.10*z` noise after each accepted depth query (xorshift32 seed `0x71a2c39d`). Shared arms multiply every accepted query in a flight by a fixed `1.10` or `0.90`. The estimator still assumes independent 10% noise in every arm, so the shared-scale cases intentionally test the effect of correlated error under a mismatched independent-noise covariance model. There is one seed and one flight per class; no repeated-seed confidence interval was measured.

Machine-readable per-arm ATE, DROW, NIS summaries, exact Wasm hashes, evaluator score paths, and baseline replay deltas are in `status.json`. One corrected depth map was staged at a time in `/dev/shm` (184,320,000 bytes) and deleted after each flight-arm. The isolated output directory totals about 51 MB.

## Reproduction and status

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -u research/stage1_20261128/depth_noise_diag/run_noise_diag.py
cat research/stage1_20261128/depth_noise_diag/status.json
```

The script is resumable: it skips flight-arm entries already marked `complete`. The unattended launch used PID 2750624, `nice -n 10`, one evaluator worker, a 7,200-second CPU-time limit, and a 1 GiB per-file limit. It completed at 2026-11-28 17:57:15 UTC.
