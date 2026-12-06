# Cheap geometry follow-up: measured 1M inference frontier

## Decision

No new geometry estimator is justified for a bounded standalone run. The prior direction and landmark-elimination families either already have stronger oracle/negative evidence, or lack a deployable standalone result. I therefore measured the actual WASM-SIMD inference cost of three existing quantized smallnet models, including both input-frame grayscale preprocess passes. This checks what model capacity a strict 1,000,000-fuel allowance buys without adding a filter path.

## Prior evidence and rejection of repetition

- `../efficiency_review_20261128/REVIEW.md` says the current MSCKF accuracy lane is stagnant and that removing the learned path regressed ATE and peak fuel. `/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/cheap/STATUS.md` reports the 24-flight `LC_ENABLE=0` change regressed mean ATE by 1.563 m and peak fuel from 3.852M to 4.220M. The earlier goats filter had 3.3–3.6 m v3val ATE versus 0.906 m for the learned-plus-visual reference. Repeating a smaller/governor-starved EKF is not a new lead.
- The standalone gyro-compensated direction work in `/data/backups/rganapa/Sebastian/gen3/research/r1/lib/r1dir.py` already has eigensolver, IRLS, RANSAC, sign, uncertainty, and joint-rotation variants. The later matched rotation diagnostic in `/data/backups/rganapa/Sebastian/gen3/research/round4_20261127/cheap_rotation/SUMMARY.md` found raw gyro was better than plain and gyro-seeded KLT on all three classes: pair error 0.32–0.45 degrees for gyro versus 1.98–10.22 degrees for seeded KLT, with 54/160 room failures for plain KLT. I did not repeat the visual direction/rotation fits.
- R5 direction-only oracle intervention was strongly negative: 2.275 m mean ATE (+1.825 m paired delta) across 24 screen flights, with room episodes including +29.134 m; see `../round5_20261128/speed_direction/RESULTS.md`. Delaying direction until native learned fusion was also rejected. A new direction estimator would need to beat this known-rotation measurement error and the learned prior on a standalone panel before any filter integration.
- The r2/r3 completed v3val runs are oracle interventions in filter source, not deployable standalone geometry: r2_orc1/2/3 reported 0.813/0.617/0.594 m, while r3_or1/2/3 reported 0.624/0.697/0.581 m on 358 episodes. These use privileged oracle states; they do not justify another initialization port. r6 has a multi-view landmark-elimination solver prototype (`/data/backups/rganapa/Sebastian/gen3/research/r6/tools/solve.py`), but no standalone per-flight result artifact was found in its research directory to establish quality or efficiency.
- The physics makes an ungated direction path particularly weak at the requested edge cases. Near-zero translation makes the epipolar normal vanish; the epipole has little directional observability; and rotation of the camera about a nonzero body-camera lever arm creates real camera translation. A direction estimate alone carries no metric scale. Under constant velocity, IMU acceleration supplies no independent scale change, so combining a direction with learned metric speed would inherit rather than resolve the speed ambiguity. The r2/r3/r6 multi-view models explicitly add integrated acceleration and gravity/bias unknowns to address that, but their oracle ATE results do not demonstrate a causal estimate.

## Actual Wasm fuel microbenchmark

The isolated script `benchmark_existing.py` regenerates each existing q16 network block with the production `mksn` generator, bounds calibration to six validation flights, compiles with `-O3 -msimd128`, and measures Wasmtime fuel for both low-resolution grayscale calls plus every model microstep. There is one CPU worker. It reads existing checkpoint weights and public validation-cache data only for q16 activation calibration. It does not run the VIO filter, change shared models, invoke a server evaluation, or access TEST745.

| Existing model | Resolution / parameters | Existing direct VAL error | Two-frame preprocessing | Neural steps | Total fuel | Fits 1M? |
|---|---:|---:|---:|---:|---:|---|
| C_lo32_kd1 | 32×24 / 48,340 | 0.440 m/s | 260,424 | 292,985 | **553,409** | Yes |
| C32c_kd | 32×24 / 102,164 | 0.362 m/s | 260,424 | 830,624 | **1,091,048** | No, by 91,048 |
| A2_kd | 64×48 / 67,604 | 0.350 m/s | 425,582 | 1,013,722 | **1,439,304** | No, by 439,304 |

The existing direct-error figures are reported in `/data/backups/rganapa/Sebastian/gen3/agents/smallnet/NOTES.md` (`val749 head-K` section); they are model-quality context, not rerun results from this microbenchmark. The 1M budget admits the smallest 32×24 model with roughly 447k fuel margin and 0.440 m/s direct error. The next 32×24 model misses the budget slightly, while the more accurate 64×48 model exceeds it by 44%. This is a useful practical frontier point, but not evidence that replacing the current velocity estimator with C_lo32 improves downstream ATE.

## Reproducibility and artifacts

Run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python \
  research/four_direction_loop/cheap_geometry_next/benchmark_existing.py \
  --out research/four_direction_loop/cheap_geometry_next/results \
  --calibration-flights 6
```

Machine-readable measurements and source/checkpoint/WASM hashes are in `results/results.json`; per-model detail and generated microbench artifacts are in `results/{C_lo32_kd1,C32c_kd,A2_kd}/`. The invocation completed successfully in about two seconds after model/calibration artifacts were available. Calibration and inference were CPU-only. No filter integration, architecture search, GPU use, or dataset download occurred.

**Recommendation:** retain the current no-go for a new cheap geometry estimator. If a future system imposes a real 1M-per-startup inference cap, C_lo32_kd1 is the only measured existing model among these three that fits including preprocessing; require a matched downstream test before considering it a candidate.
