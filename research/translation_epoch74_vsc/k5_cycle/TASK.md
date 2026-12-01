# Next Translation Research Cycle: Exploit Complementary K5 Information

Review the completed matched displacement information analysis, K5 oracle-fusion pilot, and final metric-depth diagnostics.

Do not repeat completed experiments unnecessarily. Keep production depth disabled.

## Current evidence

The epoch-74 translation network contains measurable complementary information beyond production post-vision displacement estimates.

On held-out development assets:

- K5 production endpoint error: 0.0590 m.
- K5 network endpoint error: 0.0672 m.
- K5 scalar combination: 0.0480 m.
- K5 matrix combination: 0.0474 m.
- Fitted scalar network weight: 0.534.

K5 network errors have very low pooled same-axis correlation with production displacement errors.

The network is better in horizontal and perpendicular-to-motion displacement, but worse in vertical and along-motion displacement.

K10 has substantially worse standalone accuracy and smaller complementary benefit. Prioritize K5.

The initial oracle-fusion pilot remains inconclusive:

- Exact displacement worsened ATE on all three development flights.
- One random-noise realization substantially improved the difficult warehouse flight.
- Approximately 75–83% of candidate measurements lacked the required anchor clone.
- Translation measurements were applied before endpoint vision, whereas the successful offline combination used post-vision estimates.

The objective is to determine whether the demonstrated complementary K5 information can be exploited causally and consistently.

Do not train another model or undertake major inference optimization yet.

## Workstream A: Fix clone-driven scheduling

Generate cached epoch-74 K5 predictions at all possible frame offsets, not only the existing five-frame-stride grid.

Schedule translation updates from actual production clone creation events.

When a clone is created at exposure a, make its corresponding K5 prediction available at exposure a+5.

Initially:

- Preserve the production adaptive clone policy.
- Use nonoverlapping measurement windows.
- Require exact anchor timestamps.
- Keep production A2 enabled.
- Do not add dedicated clones unless necessary.
- Provide identical translation-off controls.

Measure candidate coverage, retained-anchor availability, acceptance rates and actual update frequency.

If sufficient cached image data is unavailable, implement the minimum host-side preprocessing required to construct arbitrary valid K5 pairs.

Do not implement live WASM CNN inference yet.

Investigate the ground-truth timestamp approximation. Generate interpolated exposure-time pose labels where possible. Report remaining oracle uncertainty rather than claiming perfect ground truth without qualification.

## Workstream B: Matched-prior measurement and covariance diagnostics

This is the highest-priority scientific investigation.

At identical measurement opportunities, fork or shadow-update the estimator using the same prior state, covariance, clones and measurements.

Compare:

1. No translation.
2. Exact or best available interpolated oracle displacement.
3. Epoch-74 displacement.
4. Zero innovation with retained information.
5. Sign-reversed network innovation.
6. Multiple magnitude-matched randomized innovations.

Keep the local measurement covariance identical where required for controlled comparisons.

For each candidate, record:

- Anchor and current pose errors.
- Estimated relative displacement and its actual error.
- Predicted relative displacement covariance.
- Innovation and innovation covariance.
- Kalman gain blocks for current position, anchor position, velocity, attitude, biases and other clones.
- Immediate state corrections and truth-error alignment.
- Covariance contraction.
- Relative displacement error before and after the update.
- Absolute position error before and after the update.
- Subsequent errors at 0.25, 0.5, 1, 2 and 5 seconds.

Distinguish improving relative displacement from improving absolute position.

Investigate whether the update transfers pre-existing anchor error to the endpoint or introduces harmful attitude, velocity or bias corrections.

Audit:

- Clone covariance augmentation.
- State and clone cross-covariances.
- IMU covariance propagation.
- Clone marginalization.
- Measurement covariance whitening.
- Error-state injection.
- Covariance reset.
- Posterior symmetry and positive semidefiniteness.
- Observability consistency across actual flight sequences.

Use truth-error consistency metrics for quantities with available ground truth. Do not invent unavailable bias truth.

The existing finite-difference Jacobian and instantaneous gauge tests are necessary but insufficient to establish correct end-to-end filter behavior.

## Workstream C: Measurement placement and directional fusion

Compare translation updates:

- Before endpoint visual processing.
- After endpoint visual processing.
- After relevant A2 updates.

Begin with post-vision fusion because the successful offline combination used production post-vision estimates.

Use matched controls and document exactly which production operations occur before and after each update.

For promising update placements, compare:

1. Full 3D isotropic displacement.
2. Full 3D empirically calibrated diagonal covariance.
3. Full 3D anisotropic covariance.
4. Body X/Y displacement only.
5. Gravity-aligned horizontal displacement only.
6. Vertical displacement only, as a diagnostic.
7. Displacement perpendicular to causally estimated motion.

For state-dependent directional projections, derive the appropriate measurement Jacobians and transform uncertainty consistently.

Do not use ground-truth motion direction or gravity orientation in deployable measurements.

Start with a small number of well-motivated covariance strengths. Avoid large blind sweeps.

Log the effective displacement-space response of the Kalman update, including H K, and compare it with the approximate 0.534 scalar combination weight found offline.

Do not assume that the offline weight directly specifies the optimal Kalman gain.

## Workstream D: Determine whether the estimator is excessively sensitive to perturbations

The difficult warehouse flight improved from 1.962 to 0.714 m with one random-noise realization, while exact displacement worsened ATE.

Determine whether this is a representative response or a favorable random outcome.

Use multiple reproducible noise seeds with:

- Independent noise matching the empirical K5 covariance.
- Temporally correlated noise matching measured residual autocorrelation.
- Magnitude-matched standardized innovations.
- Zero and sign-reversed innovations.

Where useful, separately diagnose nominal-state and covariance-contraction effects.

Compare the distribution of whole-flight ATE under randomized controls against real learned and oracle measurements.

Conduct both single-update forks and repeated-update playback.

Where feasible, control later observation history to separate the direct effect of measurements from subsequent frontend and clone-policy feedback.

Label artificial fixed-history, forced-acceptance and covariance-only arms as diagnostic.

Do not attribute gains to neural information unless the learned measurements demonstrate an advantage over appropriate perturbation controls.

## Workstream E: Complete the incremental information analysis

Instrument the production estimator to obtain:

- Pre-vision displacement estimates.
- Post-vision displacement estimates.
- Same-prior IMU-only propagation.
- A2 predictions and their integration over matched windows.
- Constant-velocity predictions.

Extend the existing held-out combination analysis to:

- Production plus constant velocity.
- Network plus constant velocity.
- Production plus integrated A2.
- Production plus network plus constant velocity.
- Production plus network plus A2.

Fit combinations on separate development assets.

Investigate the surprising result that constant velocity has lower pooled K5 endpoint error than either production post-vision displacement or the CNN.

Measure how often conventional visual processing improves or worsens matched short-window displacement.

Determine whether the network adds information beyond A2 specifically.

Measure temporal and cross-axis error covariance, not only pooled same-axis correlation.

Investigate causal features that predict relative estimator and network reliability, including feature geometry, blur, warp validity and IMU motion statistics.

Do not develop another gate unless those features reliably predict complementary information on separate assets.

## Workstream F: Evaluate the simplest promising fusion policies

After completing the preceding diagnostics, select a small number of evidence-supported configurations.

Potential candidates:

- Post-vision K5 with calibrated anisotropic covariance.
- Post-vision horizontal-only K5.
- Conservative K5 with reduced update frequency.
- K5 replacing selected in-flight A2 updates.
- K5 with a simple temporally correlated measurement-error model.

Use the actual clone-driven schedule.

Evaluate on the existing development panels, then freeze promising configurations before generating a new asset-disjoint confirmation cohort.

Report:

- Overall and per-environment unaligned ATE.
- Per-flight paired differences.
- Tail-flight performance.
- Short-window displacement error.
- Horizontal and vertical position error.
- Velocity and attitude errors.
- Measurement eligibility and acceptance.
- Innovation and covariance consistency.
- Asset-clustered uncertainty.
- Guest filter fuel, clearly excluding host inference and preprocessing.

Do not claim independent confirmation from previously inspected development panels.

## Agent organization

If parallel coding agents are available, split independent workstreams:

- Agent 1: Dense prediction cache and clone-driven scheduling.
- Agent 2: Matched-prior shadow updates and covariance diagnostics.
- Agent 3: A2, IMU and constant-velocity information analysis.
- Agent 4: Perturbation controls and statistical analysis.

Use a common experiment interface, shared caches and machine-readable outputs. Avoid redundant playback or conflicting source changes.

The coordinating agent should review intermediate results before launching broader trajectory sweeps.

## Decision criteria

Continue translation development only if the model's complementary information can be converted into reproducible trajectory improvements.

If oracle measurements improve relative motion but worsen absolute trajectory error, investigate correction distribution, covariance and estimator observability.

If random perturbations achieve similar benefits to learned predictions, prioritize estimator stability.

If horizontal-only or anisotropic fusion succeeds, pursue that before more complicated models.

If constant velocity or existing A2 information accounts for most of the improvement, prioritize cheaper estimator modifications.

If the existing network demonstrates robust trajectory gains, then investigate compression, sparse KLT-based predictors, reusable image encoders and actual WASM deployment.

Do not prioritize training, quantization, CNN architecture search, or K10 development before establishing this downstream benefit.

Produce actual experiments, machine-readable results, reproducible commands, and a concise explanation of the mechanism. Clearly report uncompleted tasks.

The central question is:

Why does a simple offline combination reduce K5 displacement error by nearly 20%, while directly injecting even near-exact relative displacement into our MSCKF can worsen full-flight ATE?

Resolve that discrepancy before investing in additional neural models.