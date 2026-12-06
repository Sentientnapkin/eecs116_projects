# K5 Translation: Establish Causal Benefit and Long-Horizon Accuracy

Review the completed clone-driven scheduling, shadow-update diagnostics, perturbation audit and incremental-information analysis.

Do not repeat completed work. Keep production depth disabled and do not train or optimize neural networks yet.

## Current evidence

Clone-driven K5 scheduling resolved the missing-anchor problem. The learned arm accepted 543 of 544 updates across three development flights.

Full-flight ATE:

- Room: baseline 0.143 m, oracle 0.192 m, CNN 0.118 m.
- Warehouse: baseline 1.962 m, oracle 1.191 m, CNN 0.685 m.
- Forest: baseline 0.303 m, oracle 0.381 m, CNN 0.414 m.

Matched-prior diagnostics on five early warehouse updates showed relative displacement error falling from 13.1 cm to 6.8 cm with CNN and 6.4 cm with oracle. Absolute-position benefit was not established.

Randomized oracle-noise trials on the older sparse schedule frequently beat the learned arm. These cannot be directly compared with the new clone-driven results.

On held-out room and warehouse assets, production plus constant velocity achieved 4.21 cm offline endpoint error. Adding CNN reduced this to 3.70 cm. Forest generalization and incremental information beyond A2 remain unresolved.

The objective is to determine whether the CNN provides useful long-horizon information and whether that information can improve trajectories consistently under causal fusion.

## Priority 1: Matched clone-driven fusion comparison

Use the completed clone-driven scheduling implementation and cached K5 predictions.

Compare the following sources under identical measurement formulations, covariance assumptions and scheduling policies:

- Translation off.
- Epoch-74 CNN.
- Interpolated ground-truth displacement.
- Ground truth plus empirical independent prediction noise.
- Ground truth plus temporally correlated prediction noise.
- Constant-velocity motion prior.
- A2-derived motion estimate, where causally available.
- Zero innovation with retained measurement information.
- Sign-reversed CNN innovation.
- Magnitude-matched randomized innovations.

Use multiple reproducible seeds for randomized controls. Start with 8–12 seeds on the diagnostic flights and expand only where uncertainty remains material.

Distinguish noisy oracle measurements, which retain useful ground-truth information, from randomized innovations around the current filter estimate, which serve as information-free perturbation controls.

For constant velocity and A2-derived measurements, explicitly account for their dependence on the existing state and previously consumed measurements. Do not assume they are independent external sensors. Artificial measurement injection may be used as a labeled diagnostic.

Prioritize post-vision fusion, matching the estimator outputs used in the successful offline combination. Retain a pre-vision comparison and precisely document placement relative to A2 and clone marginalization.

Use the same scheduling policy across normal closed-loop arms. Because adaptive cloning may change after updates, also perform matched-timestamp or fixed-history diagnostic comparisons where feasible.

Report actual update counts, covariance assumptions and measurement eligibility.

## Priority 2: Long-horizon error analysis

Determine whether improvements in K5 displacement error translate into reduced accumulated drift.

For production, CNN, constant velocity, integrated A2 and their fitted combinations, evaluate accumulated displacement error over windows of:

- 0.25, 0.5, 1, 2, 5, 10 and 20 seconds.
- Entire available trajectories where meaningful.

Use contiguous nonoverlapping K5 predictions and transform displacement vectors into a consistent coordinate frame before accumulation.

Evaluate two orientation conditions:

1. Production-estimated anchor orientations.
2. Ground-truth orientations for diagnostic isolation of translational errors.

Do not use ground-truth orientations for deployable predictions.

Measure:

- Mean accumulated endpoint error.
- Signed horizontal and vertical drift.
- Flight-wide displacement bias.
- Error autocorrelation at multiple lags.
- Low-frequency error power.
- Cross-correlation between prediction sources.
- Performance across environments.

Compare whether weights optimized for individual K5 endpoint errors also improve long-window displacement errors.

Fit alternative combination weights that explicitly minimize accumulated 1–10 second displacement error. Fit on development assets and evaluate on separate assets.

Do not assume an improvement in short-window accuracy necessarily improves long-horizon drift.

Investigate whether the CNN's persistent residual correlation limits its usefulness despite complementary individual predictions.

## Priority 3: Expand matched-prior diagnostics

Extend the existing five-update warehouse shadow analysis to representative updates throughout room, warehouse and forest flights.

At identical prior states, covariance matrices and measurement timestamps, compare:

- Oracle.
- CNN.
- Constant-velocity diagnostic.
- Zero innovation.
- Randomized magnitude-matched innovations.

Record:

- Relative displacement error before and after.
- Absolute current-position error before and after.
- Anchor-position error before and after.
- Velocity and attitude errors.
- Kalman gain blocks.
- State correction directions.
- Covariance contraction.
- Subsequent error growth.

Evaluate errors after 0.25, 0.5, 1, 2 and 5 seconds using forked rollouts for selected updates.

Determine whether relative-motion improvements consistently improve absolute position or merely make the current pose more consistent with an erroneous anchor.

Investigate whether attitude and bias corrections explain delayed regressions. Ground-truth sensor biases are unavailable, so do not claim bias-error measurements.

Audit posterior PSD and covariance reset behavior across actual flight updates, not just synthetic states.

## Priority 4: Compare full-state fusion against simpler correction mechanisms

Test a small number of well-motivated alternatives:

1. Standard full-state relative-displacement EKF.
2. Post-vision full-state fusion.
3. Horizontal-only displacement measurements.
4. Anisotropic covariance based on empirical K5 errors.
5. Restricted position and velocity correction.
6. Corrections that protect attitude and bias states.
7. Separate causal output-level displacement fusion without changing the MSCKF's internal state.

For restricted-state updates, use an appropriate constrained-gain or Schmidt-style covariance formulation. Do not simply discard parts of the nominal correction while applying an inconsistent covariance update.

For output-level fusion, maintain an independent corrected trajectory and compare causal nonoverlapping displacement accumulation with the unchanged production output.

Account for anchor and endpoint orientation conventions. Do not assume that corrected displacement can be accumulated without drift.

Compare effective measurement strength with the successful offline combination, but do not directly equate the fitted scalar weight with an optimal Kalman gain.

Start with a few meaningful variants rather than a large Cartesian product.

The goal is to determine whether CNN information helps but is being distributed poorly across the full filter state.

## Priority 5: Investigate the constant-velocity opportunity

Constant velocity is unexpectedly competitive at K5.

Determine whether this originates from:

- Accurate production velocity estimates.
- Smooth underlying drone motion.
- Harmful acceleration propagation.
- Visual-update position jitter.
- A2 corrections.
- Attitude or accelerometer-bias errors.

Instrument production to compare matched:

- Constant-velocity predictions.
- Same-prior IMU-only propagation.
- Pre-vision estimates.
- Post-vision estimates.
- Integrated A2 predictions.

Measure which operations improve or worsen short-window and long-window motion accuracy.

Investigate inexpensive estimator modifications suggested by these diagnostics, such as better weighting of short-horizon motion predictions, improved velocity handling or reduced visual-update jitter.

Do not treat constant velocity as a universally correct motion model. Analyze high-acceleration and direction-changing intervals separately.

Determine whether the CNN adds useful information after these cheaper improvements.

## Priority 6: Broader evaluation

Use the existing 48 development flights to screen a small number of promising configurations.

Do not select candidates solely on their ability to rescue warehouse 9300313.

Report results:

- Across all flights.
- By environment.
- With the difficult warehouse flight excluded.
- With leave-one-asset-out analysis.
- Across baseline-error quantiles.
- Across motion regimes.

Use equal-flight weighting for competition-level ATE.

Compare actual CNN performance with the distribution of randomized controls.

Report paired, asset-clustered uncertainty.

If a small number of variants demonstrate consistent improvement, freeze them and evaluate on fresh asset-disjoint confirmation flights.

Do not generate another confirmation cohort before identifying a promising development configuration.

## Parallel agent organization

If Terra or other subagents are available, use four independent workstreams:

- Agent A: Matched clone-driven fusion, placement and randomized controls.
- Agent B: Long-horizon displacement error and temporal bias analysis.
- Agent C: Matched-prior state correction diagnostics and covariance audit.
- Agent D: Constant-velocity, IMU, A2 and inexpensive estimator alternatives.

Reuse existing caches, code and replay infrastructure. Assign disjoint experimental directories to prevent conflicting edits.

Subagents should return concise results, numerical tables, relevant source paths, limitations and recommendations. Avoid redundant repository exploration and excessive narrative reports.

The coordinating agent should synthesize findings and launch further experiments only when justified by measured evidence.

## Decision criteria

Proceed toward CNN deployment only if:

- CNN corrections outperform information-free perturbation controls.
- Improvements extend beyond a single difficult warehouse flight.
- CNN contributes beyond existing A2 and constant-velocity information.
- Useful information survives over longer trajectory horizons.
- A causal fusion policy demonstrates reproducible downstream ATE improvements.

If output-level fusion succeeds but full-state EKF fusion fails, prioritize filter consistency and correction distribution.

If constant velocity provides most of the achievable benefit, prioritize the cheaper estimator improvement.

If CNN improves individual endpoint estimates but not accumulated motion, investigate persistent bias and alternative training objectives before compression.

If oracle measurements help consistently while CNN does not, identify which prediction errors prevent the network from realizing the oracle benefit.

Do not begin quantization, architecture search, new training or expensive WASM optimization until these questions are resolved.

Produce actual measured experiments, reproducible commands, machine-readable results and a concise report. Clearly identify uncompleted work.

The central questions are:

1. Does CNN information reduce accumulated drift rather than merely short-window error?
2. Does CNN fusion outperform equally strong but information-free perturbations?
3. Can we obtain comparable improvements from the existing estimator at negligible computational cost?