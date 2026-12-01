# Geometry-gated depth mechanism

The gate, decision frame, and two-second exposure cutoff come from
[the previous 32-flight run](../gates/confirmation_summary.json). All
five activated cases are retained, including the regression. The source
ablation reuses the same production-derived 0.30 log-depth-row WASM for
depth off and every map-based arm except the explicit uncertainty and
zero-innovation interventions. Each exposure remains attached to its
original clone. The CNN and control reproduce the frozen gate scores to
within 1e-8 m ATE.

## Reproduce

Run from the repository root with the original workstation environments.
Heavy jobs can be launched with `setsid timeout` as in the previous
[reproduction instructions](../gates/README.md).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
depth_py=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
work=research/vsc_metric_depth/mechanism
"$depth_py" "$work/depth_sources.py"
"$depth_py" "$work/depth_sources.py" --seed 223 --noise-only
"$depth_py" "$work/depth_sources.py" --seed 337 --noise-only
"$depth_py" "$work/trace.py"
"$depth_py" "$work/analyze_trace.py"
"$depth_py" "$work/interventions.py"
bash "$work/holdout/generate.sh"
```

The first command compares full CNN depth, rendered depth, rendered depth
with independent log noise (σ 0.25), rendered depth with a persistent
episode-wide log scale error (σ 0.18), the CNN corrected by its rendered
frame-median scale, and CNN fusion with σ 0.60. Representation ablations
include 16×12, 8×6, and 4×3 regional medians, one scene median, two spatially
assigned near/far quantiles, spatial shuffle, and a fixed 8 m map. The
zero-innovation control retains depth Jacobians but sets the depth residual
to zero. It still changes the projected visual update.

`telemetry/*/trace.npz` stores per-frame state, world-axis errors, A2
predictions/innovations and velocity corrections, nominal bias estimates,
covariance marginals, the net corrections of visual batches, and up to
512 per-track depth rows. `errors.csv` exposes per-frame errors in each
flight directory. `trace_summary.json` records the first and last depth
batches, per-axis errors, and early A2 events. A visual batch correction
includes the bearing rows and other tracks in that batch. It is not a
per-factor marginal contribution. Bias ground truth is absent; report the
bias estimates only. Instrumented trace fuel is excluded from deployment
comparisons.

`interventions.py` compares depth-off against a six-frame minimum clone
spacing during the gated startup interval and a 2× standard deviation
for the first A2 update after the gate. It also injects one low-noise
truth-derived velocity measurement (0.02 m/s) or gravity-direction
measurement (0.003 component standard deviation) at the first eligible
step, separately and together. These oracle diagnostics use the current
state covariance and retain the existing clones and past outputs.

The independent holdout uses four new seeded meshes and 12 fixed
trajectories, two assets per environment with benchmark hover, benchmark
mid-flight, and free-yaw mid-flight per asset. The generator hashes each
mesh and excludes assets in the depth CNN training/selection manifests,
the prior depth comparison and the gate confirmation. These are new
meshes within the same procedural scene families. Holdout comparison arms
are control, CNN depth, exact rendered depth, 8×6 CNN depth, and the cheap
A2 weighting policy. Ground truth enters scoring and exact-depth
diagnostics only. No hidden submissions are made.

After all 12 flights score, run
`"$depth_py" "$work/holdout/summarize_assets.py"` to produce the
asset-cluster intervals. See [RESULTS.md](RESULTS.md) for measured outcomes.
