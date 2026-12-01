# Expanded matched depth-noise gate

Status: complete, 48/48 unique noise arms across six frozen validation flights. No second evaluator process was launched. The run reused the corrected depth24 no-depth and perfect-depth score records as matched controls. The six-flight cohort and source hashes were frozen before the expanded noise results were read. Four flights have an older no-depth anchor and all four match exactly; two older anchor ATEs were not retained. Control differences are therefore paired by the same episode and evaluator protocol, though the two missing historical anchor checks cannot be independently repeated from that old screen.

All perturbed arms retain the same estimator covariance `sigma_z=max(0.10*z, 0.005 m)`. IID perturbations are Gaussian after each accepted interpolated depth lookup (5% once; 10% with three xorshift32 seeds). Shared arms multiply every accepted lookup for the episode by one fixed scale. These shared errors remain deliberately unmodeled as correlated in the estimator. The experiment tests estimator sensitivity to error structure; it does not calibrate sensor noise.

## Paired ATE, meters

Each mean below averages two flights within a class. `Δ perfect` compares the perturbed depth arm with the matched perfect-depth result; `Δ no-depth` compares it with the matched no-depth result.

| Class | No-depth | Perfect depth | Arm | Mean ATE | Δ perfect | Δ no-depth |
|---|---:|---:|---|---:|---:|---:|
| Room | 0.248560 | 0.319683 | IID 5%, seed 116 | 0.264803 | −0.054880 | +0.016243 |
| Room | 0.248560 | 0.319683 | IID 10%, seeds 116/117/118, mean | 0.260663 | −0.059053 | +0.012103 |
| Room | 0.248560 | 0.319683 | Shared +5% | 0.245488 | −0.074194 | −0.003072 |
| Room | 0.248560 | 0.319683 | Shared −5% | 0.272606 | −0.047077 | +0.024046 |
| Room | 0.248560 | 0.319683 | Shared +10% | 0.280612 | −0.039071 | +0.032052 |
| Room | 0.248560 | 0.319683 | Shared −10% | 0.344149 | +0.024466 | +0.095589 |
| Warehouse | 0.636475 | 0.383230 | IID 5%, seed 116 | 0.452487 | +0.069258 | −0.183988 |
| Warehouse | 0.636475 | 0.383230 | IID 10%, seeds 116/117/118, mean | 0.561116 | +0.177887 | −0.075359 |
| Warehouse | 0.636475 | 0.383230 | Shared +5% | 0.456466 | +0.073237 | −0.180009 |
| Warehouse | 0.636475 | 0.383230 | Shared −5% | 0.811467 | +0.428238 | +0.174992 |
| Warehouse | 0.636475 | 0.383230 | Shared +10% | 0.986640 | +0.603411 | +0.350165 |
| Warehouse | 0.636475 | 0.383230 | Shared −10% | 1.250179 | +0.866949 | +0.613704 |
| Forest | 0.451474 | 0.466747 | IID 5%, seed 116 | 0.532797 | +0.066050 | +0.081323 |
| Forest | 0.451474 | 0.466747 | IID 10%, seeds 116/117/118, mean | 0.818279 | +0.351532 | +0.366805 |
| Forest | 0.451474 | 0.466747 | Shared +5% | 0.803708 | +0.336961 | +0.352234 |
| Forest | 0.451474 | 0.466747 | Shared −5% | 0.693449 | +0.226702 | +0.241975 |
| Forest | 0.451474 | 0.466747 | Shared +10% | 0.632620 | +0.165873 | +0.181146 |
| Forest | 0.451474 | 0.466747 | Shared −10% | 0.970221 | +0.503474 | +0.518747 |

Across all six flights, the mean paired change from perfect depth was +0.026809 m for IID 5%, +0.156788 m across the 18 IID 10% seed-flight pairs, +0.112001 m for shared +5%, +0.202621 m for shared −5%, +0.243404 m for shared +10%, and +0.464963 m for shared −10%. IID 10% was seed sensitive: mean paired change by seed was +0.255455, +0.106469, and +0.108442 m. The worst IID 10% flight-seed regression was +1.073575 m. These six-flight results are heterogeneous and not a general performance claim.

Across the 48 noise-flight outcomes, 34 were worse than that flight's perfect-depth control. Regressions above 0.5 m occurred in 0/6 IID 5%, 1/18 IID 10%, 1/6 shared +5%, 1/6 shared −5%, 1/6 shared +10%, and 2/6 shared −10%. Shared −10% was worse than perfect depth on all six flights and had the largest worst-flight regression (+1.396493 m). The no-depth to perfect-depth pair itself improved on three of six flights and regressed on three, so benefits from perfect depth are not consistent across this small cohort.

### Fuel

The evaluator records `median_fuel_per_frame`, `p95_fuel_per_frame`, and `peak_fuel_per_frame`. New-arm results include all three. Mean per-arm p95 fuel spans 3.074–3.090 million fuel/frame; the perfect-depth reused controls span 3.092–3.127 million and no-depth controls 3.072–3.114 million on this cohort. This suggests similar evaluator cost in these runs; it is not a target hardware benchmark.

The earlier three-flight shared ±10% arms were reused as exact-protocol reference values: all six Wasm SHA values and ATEs match the expanded replay. This verifies protocol identity, though those three pairs were redundantly executed again by the expanded job. IID 10% seed 116 is a new seed and does not reuse the earlier single-seed IID result.

## Shared-scale fusion gate

For depth observations `z` with independent feature covariance `D`, one shared fractional scale perturbation `alpha ~ N(0, sigma_scale^2)` gives

`R = D + sigma_scale^2 * z z^T`.

This is rank one and has off-diagonal terms. The current estimator adds each depth row inside `feature_rows` ([r4_depth_oracle.c](/data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/depth/builds/r4_depth_oracle.c:39666)), whitens it using its own scalar `sigma_z` ([depth row construction](/data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/depth/builds/r4_depth_oracle.c:39747)), locally eliminates the landmark, then stacks resulting rows assuming the ordinary white-noise update in `build_rows` ([row stacking](/data/backups/rganapa/Sebastian/eecs116_projects/research/stage1_20261128/depth/builds/r4_depth_oracle.c:39968)). It does not carry a common scale latent or cross-landmark covariance. Merely adding the shared scale contribution to each diagonal variance would still be wrong.

The standalone synthetic matrix check at 5% and 10% scale uncertainty passed 250,000-sample covariance calibration. For depths `[2,3,5] m` and 10% independent feature noise, the exact shared covariance gives scale-direction information 75, while ignoring the shared scale gives 300; using only marginal variances gives 150. At 5%, those values are 171.43, 300, and 240. Evidence is in `correlation_gate_evidence.json`; reproduce with `python correlation_gate.py` in the configured venv.

**Decision: block estimator-side shared-scale ATE comparison until a backend preserves the common scale variable (or exact rank-one covariance) across feature elimination and the stacked update.** This round did not run a purported “correlation-aware” evaluator arm because the current local feature update cannot apply that covariance. No scalar covariance inflation was presented as a correct correlated model. A valid next backend should have a synthetic cross-covariance/NIS test and exact depth-off parity before any flight comparison.

## Reproduction and status

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/depth_noise_expanded/freeze_cohort.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -u research/stage1_20261128/depth_noise_expanded/run_expanded.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/stage1_20261128/depth_noise_expanded/correlation_gate.py
cat research/stage1_20261128/depth_noise_expanded/status.json
```

The completed run used one evaluator worker, `nice -n 10`, a 21,600-second CPU-time limit, 2 GiB per-file limit, 2 GB persistent-output hard cap, and one 184,320,000-byte map in `/dev/shm` at a time. It passed the shared 600 GB capacity check. No test745, server run, or best-build change occurred.
