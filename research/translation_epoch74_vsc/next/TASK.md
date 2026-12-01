# Research Task: Optimal Integration of the Epoch-74 Relative Translation Network into snace_vsc

## Objective

Investigate whether the trained relative translation network provides useful incremental information beyond the existing production `snace_vsc` MSCKF and A2 velocity anchors.

If it does, determine the most accurate, statistically consistent, and computationally feasible method of incorporating its predictions.

The competition objectives are mean unaligned trajectory error and maximum WASM fuel consumed on any frame.

The production system scores 0.391 m mean ATE at 3.83M peak fuel on the server.

Keep metric depth disabled. The recent metric-depth investigations failed independent confirmation and did not establish a production-worthy integration. Apply the lessons from those experiments rather than repeating the same research pattern.

## Existing translation network

The pinned epoch-74 network predicts three-dimensional displacement of the body origin between two camera exposure timestamps, expressed in the earlier body frame:

`d_ab = R_a^T (p_b - p_a)`

It supports:

- K5: approximately 0.25-second intervals.
- K10: approximately 0.50-second intervals.

Inputs:

- Older 64×48 grayscale image.
- Newer grayscale image rotation-compensated using gyro and calibration.
- Warp-validity mask.
- Two calibrated ray-coordinate planes.
- Nineteen auxiliary IMU, duration, horizon and camera-intrinsic values.

The model contains 683,475 parameters.

Mean endpoint errors on the 24-flight local comparison panel are:

- K5: 0.065 m.
- K10: 0.130 m.

The existing single-flight K5 fusion experiment worsened ATE from 0.428 to 0.532 m. Only 41 of 239 candidate measurements were fused because the remaining 198 lacked an exact retained start clone. The measurement used a fixed 0.35 m per-axis standard deviation.

The standalone C/WASM implementation matches PyTorch closely and consumes approximately 98.3M fuel per inference, excluding live input preparation.

Do not interpret the existing single-flight replay as a definitive assessment of translation fusion.

## Research principles

- Use the exact production-equivalent `snace_vsc` estimator as the primary baseline.
- Separate prediction quality, incremental information, measurement formulation, scheduling, and deployment cost.
- Use matched timestamps and body-frame conventions throughout.
- Establish oracle headroom before tuning neural fusion extensively.
- Account for shared information with A2, the MSCKF frontend, and IMU propagation.
- Avoid tuning on confirmation cohorts.
- Keep host-injected accuracy experiments separate from deployable fuel measurements.
- Preserve the strongest production system and maintain reproducible research variants.
- Do not begin expensive model redesign until the existing model demonstrates meaningful downstream value.

## Phase 1: Establish whether the network provides incremental information

This is the highest-priority phase.

For every available K5 and K10 prediction, construct matched displacement estimates from:

1. Ground truth.
2. Epoch-74 translation network.
3. Production MSCKF before the endpoint visual update.
4. Production MSCKF after the endpoint visual update.
5. IMU propagation initialized from the same estimated state.
6. Integrated A2 velocity estimates, where causal coverage permits.
7. Constant velocity prediction.
8. Other inexpensive existing geometric estimates.

Ensure that all predictions correspond to the same body origin, exposure timestamps, interval duration and coordinate convention.

For the MSCKF, compare both displacement error using its own estimated anchor orientation and diagnostic displacement error expressed using the ground-truth anchor orientation. The latter separates translation error from attitude error and is not deployable.

Measure:

- Mean and median endpoint error.
- Per-axis RMSE and signed bias.
- Relative error versus true displacement magnitude.
- Along-motion and perpendicular-to-motion errors.
- Gravity-aligned vertical and horizontal errors.
- Performance versus speed, acceleration and angular rate.
- Performance versus image blur and warp-validity fraction.
- Performance versus visual geometry, feature count and parallax.
- Environment-specific performance.
- Temporal error autocorrelation.
- Error cross-covariance between MSCKF, A2 and translation predictions.

Investigate whether the network is most useful precisely when the existing estimator has large relative-motion errors.

Compute offline scalar and matrix-weighted combinations of MSCKF, A2 and network displacement estimates to estimate achievable incremental information.

Fit combination weights on development flights and evaluate them on separate assets. Clearly distinguish these offline combinations from deployable filter updates.

Investigate whether the network provides useful independent information along particular axes even if its aggregate endpoint error is worse than the MSCKF.

## Phase 2: Diagnose what the model learns

K5 and K10 have nearly identical equivalent average-velocity endpoint errors of approximately 0.26 m/s.

Investigate whether the model behaves primarily as a learned average-velocity predictor or genuinely extracts useful two-image relative-motion information.

Use diagnostic input ablations:

- Remove or mask auxiliary IMU values.
- Remove the older image.
- Replace the newer image with the older image.
- Shuffle newer images.
- Disable rotation compensation.
- Modify warp-validity information.
- Evaluate sensitivity to individual auxiliary variables.

Recognize that masking existing inputs may create out-of-distribution examples. Use properly trained ablated models if the distinction becomes important.

Where inexpensive, compare against:

- IMU-only prediction.
- Single-image velocity or displacement prediction.
- A2-derived displacement.
- Classical gyro-compensated optical-flow statistics.

For matched intervals, compare direct K10 predictions against the composition of two K5 predictions, accounting for the relative orientation between their body frames.

Determine whether longer horizons offer complementary information or simply integrate similar velocity bias.

Do not train substantial new networks during this phase unless required to resolve a specific hypothesis.

## Phase 3: Correct measurement formulation and scheduling

Implement a common relative-displacement measurement interface supporting:

- Network predictions.
- Ground-truth displacement.
- Synthetic noisy displacement.
- A2-derived displacement.
- Disabled measurement control.

The measurement function is:

`h(x) = R_a^T (p_b - p_a)`

Derive Jacobians for the actual `snace_vsc` attitude error convention and clone parameterization.

Verify:

- Finite-difference Jacobians.
- Correct anchor-frame rotation.
- Body-origin versus camera-origin conventions.
- Camera–IMU lever-arm handling where needed.
- Exposure timestamp alignment.
- Correct covariance cross-blocks.
- Global translation and yaw gauge consistency.
- Symmetric positive semidefinite posterior covariance.

Do not rotate the measurement into the world frame and treat the anchor orientation as perfectly known.

### Scheduling

Prioritize clone-driven inference:

When an existing pose clone is created, retain its image and timestamp. Schedule K5 or K10 inference when the corresponding later exposure arrives.

This should eliminate most missing-anchor failures without changing the standard clone policy.

Compare against:

- Fixed five-frame cloning.
- Dedicated translation clones, if necessary.
- K5-only scheduling.
- K10-only scheduling.
- Mixed K5/K10 scheduling.

For every modified clone policy, include a matched translation-off control.

Initially use nonoverlapping windows where practical. Do not introduce heavily overlapping measurements until basic fusion is established.

Record exact measurement eligibility, retention and acceptance rates.

Distinguish missing clones, unavailable predictions, invalid timestamps, innovation rejection and other failures.

For delayed inference, retain both relevant pose clones and update their relative displacement once the result becomes available. Do not associate a delayed prediction with the current pose.

## Phase 4: Establish the oracle ceiling

Using the same scheduling and measurement formulation, compare:

1. Translation off.
2. Exact ground-truth relative body displacement.
3. Ground truth with independent Gaussian noise matching empirical K5/K10 residuals.
4. Ground truth with anisotropic error.
5. Ground truth with temporally correlated error.
6. Ground truth with systematic motion-dependent scale or directional bias.
7. Epoch-74 predictions.
8. A2-derived displacement.

Use multiple random realizations for synthetic noise.

Test exact displacement with both small and realistic measurement covariances. Do not use a zero covariance matrix.

Unlike the depth oracle, exact body displacement has an unambiguous ground-truth definition and no landmark association problem.

Use ground truth only to construct explicitly labeled oracle measurements and evaluate errors.

Determine:

- How much headroom exists for accurate relative translation.
- How rapidly that benefit disappears with realistic prediction noise.
- Whether temporal correlation or persistent bias is especially damaging.
- Whether the learned model retains useful information.
- Which state directions respond most beneficially.

If exact relative displacement cannot improve the production estimator, diagnose the measurement formulation, update consistency and relevant observability before continuing with extensive neural tuning.

## Phase 5: Calibrate measurement uncertainty

The existing fixed 0.35 m per-axis standard deviation was not justified by the measured prediction residuals.

Estimate empirical residual means and full 3×3 covariance matrices separately for K5 and K10.

Compare:

- Isotropic covariance.
- Per-axis diagonal covariance.
- Full anisotropic covariance.
- Bias-corrected predictions.
- Motion-dependent covariance.
- Image-quality-dependent covariance.
- Geometry-dependent covariance.
- Conservative covariance inflation.

Use inexpensive conditional uncertainty models before adding neural uncertainty outputs.

Investigate reliability using:

- Speed and displacement magnitude.
- Angular rate.
- Acceleration.
- Image blur.
- Warp-validity fraction.
- Visual feature geometry.
- Tracking quality.
- Available A2 estimates.

Fit calibration on separate development flights.

Evaluate predictive residual calibration, conditional NIS, rejection rates and downstream state errors.

Do not assume low NIS means the measurement improves trajectory accuracy. The depth experiments established that locally plausible innovations can worsen long-term ATE.

## Phase 6: Address correlations with existing measurements

The network uses images and IMU samples already consumed by the production estimator.

Investigate correlation with:

- IMU propagation error.
- Existing MSCKF visual updates.
- A2 velocity errors.
- Previous translation predictions.
- Overlapping K5/K10 windows.

Estimate empirical cross-covariances using matched ground-truth evaluation.

Compare fusion configurations:

- Production MSCKF plus A2.
- MSCKF plus translation without in-flight A2.
- MSCKF plus A2 plus translation.
- Alternating A2 and translation updates.
- Translation replacing selected A2 updates.
- Translation restricted to conditions where the current estimator demonstrably lacks information.

Initially preserve the existing startup A2 behavior.

Investigate whether translation should complement A2 or replace part of it.

Start with nonoverlapping prediction windows, then evaluate increased overlap and covariance inflation if warranted.

If evidence supports substantial shared measurement correlation, investigate correlation-aware fusion, conservative information weighting or other statistically appropriate methods. Do not implement a complicated cross-covariance filter without evidence that it is necessary.

## Phase 7: Matched-prior causal diagnostics

At selected translation-update opportunities, fork or shadow-update the estimator from an identical prior state and covariance.

Compare:

- No translation update.
- Actual network measurement.
- Exact oracle displacement.
- A2-derived displacement.
- Zero innovation with retained measurement information.
- Sign-reversed innovation.
- Randomized, magnitude-matched innovation controls.

Use reproducible seeds for random controls.

Record immediate corrections to:

- Current position.
- Current velocity.
- Attitude.
- Accelerometer and gyro biases.
- Anchor pose.
- Other retained clones.
- State covariance.

Measure alignment between the state correction and true state error where ground truth exists.

Evaluate immediate errors and errors after 0.25, 0.5, 1, 2 and 5 seconds, as well as full-flight ATE.

Separate nominal-state and covariance-contraction effects diagnostically if needed.

Determine whether the learned measurements outperform matched perturbations rather than simply altering the subsequent estimator trajectory.

This is especially important given the unexplained early-state sensitivity observed during metric-depth experiments.

## Phase 8: Evaluate alternative fusion formulations

If the network provides meaningful information, compare the direct relative-pose measurement against alternatives.

Possible approaches:

- Standard clone-to-current displacement factor.
- Historical clone-to-clone displacement factor with delayed arrival.
- Window-average velocity measurement using the displacement and actual interval duration.
- Relative displacement in a gravity-aligned frame, with correctly transformed uncertainty and attitude dependence.
- Selected directional components of displacement.
- Robust or attenuated state corrections.
- Selective replacement of existing learned velocity measurements.
- Translation used as a motion prior during visual degeneracy.

Do not naively treat displacement divided by duration as instantaneous endpoint velocity.

Use IMU integration or an appropriate window-average velocity measurement model if comparing velocity formulations.

Investigate whether vertical, forward, or lateral displacement alone is particularly useful.

Prioritize the simplest formulation that preserves useful information and generalizes across flights.

Review TLIO: Tight Learned Inertial Odometry and relevant stochastic-cloning learned-odometry literature for measurement formulation, uncertainty and overlapping-window treatment.

## Phase 9: Independent accuracy evaluation

Use staged evaluation rather than a complete Cartesian product of every possible configuration.

Begin with a small representative development subset.

Expand promising variants to the existing 24-flight panel and other available development cohorts.

Once a small number of configurations are frozen, evaluate them on new asset-disjoint confirmation flights.

Include rooms, warehouses and forests, as well as diverse motion profiles.

Report:

- Mean and median unaligned ATE.
- Worst-flight and tail ATE.
- Per-environment and per-flight results.
- Horizontal and vertical errors.
- Short-window displacement errors.
- Velocity and attitude errors.
- Measurement eligibility and acceptance.
- Conditional improvement when translation is used.
- Paired confidence intervals.
- Asset-level generalization.

Do not select a favorable gate or measurement configuration using the confirmation results and then claim independent validation.

## Phase 10: Computational profiling and deployment feasibility

Only proceed with major optimization if the existing translation predictions demonstrate reproducible downstream benefit.

Profile the existing 98.3M-fuel C/WASM implementation.

Measure:

- Fuel by convolution and fully connected layer.
- Arithmetic and indexing overhead.
- Activation costs.
- Input preparation.
- Rotation compensation and image warping.
- Compiler optimization effects.
- Available WASM SIMD support.
- Quantization opportunities.

Investigate:

- Reduced channel widths.
- Depthwise separable convolution.
- Reduced image resolution.
- Quantized inference.
- Smaller fully connected layers.
- Teacher-student distillation.
- Shared representations with A2.
- Feature caching across prediction windows.

Evaluate architecture changes by retained trajectory improvement, not only standalone endpoint error.

## Phase 11: Alternative low-cost learned translation models

If the information analysis establishes that gyro-compensated visual motion provides useful complementary information, investigate models that reuse the existing frontend.

A particularly promising option is a small network consuming KLT feature tracks rather than raw image pairs.

Possible inputs:

- Anchor and endpoint normalized coordinates.
- Gyro-compensated optical flow.
- Tracking residuals.
- Track length and age.
- Available triangulated depths.
- Feature geometry and conditioning.
- IMU statistics.
- A2 velocity estimates.
- Camera calibration.

Potential architectures:

- Small shared per-feature MLP with permutation-invariant pooling.
- Fixed spatial flow-grid encoder.
- Regional motion statistics with a small MLP.
- Lightweight attention over selected informative tracks, if computationally justified.

Compare these against the image-based translation teacher.

Also investigate an architecture with separate reusable image encoders and a small temporal fusion head.

This could allow anchor-image processing before the endpoint exposure arrives and reuse image representations across prediction windows.

Train any new model with a clear accuracy–fuel target derived from the preceding experiments.

Where appropriate, predict a calibrated displacement covariance alongside the mean.

## Phase 12: Distributed inference and asynchronous measurement arrival

Because the competition measures maximum per-frame fuel, reduced invocation frequency alone is insufficient.

Investigate distributing inference across frames.

Account for:

- Existing variable estimator fuel.
- Anchor and endpoint clone retention.
- Model inference completion time.
- Scheduling and memory overhead.
- Delayed measurement effects.
- Dropped or stale predictions.
- Additional covariance-state dimensions.

Simulate inference delays in host-injected playback before implementing expensive scheduling machinery.

Measure actual integrated WASM peak fuel for final candidate systems, including preprocessing and measurement fusion.

Maintain an accuracy–fuel Pareto frontier.

## Research priorities and stopping criteria

Start with these five tasks:

1. Matched K5/K10 displacement comparison against production MSCKF and A2.
2. Prediction error correlation and incremental-information analysis.
3. Clone-driven measurement scheduling.
4. Matched exact-displacement and noisy-oracle fusion.
5. Empirically calibrated learned translation fusion.

Use the results to dynamically prioritize subsequent research.

If the network adds little information beyond MSCKF and A2, deprioritize it or redesign the prediction target.

If exact displacement improves trajectories but the existing network does not, identify the specific prediction errors responsible.

If both improve trajectories, establish independent generalization and then prioritize computational optimization.

If the model improves only one state direction or operating regime, investigate a smaller specialized predictor.

If apparent improvements do not outperform matched perturbation controls, investigate estimator sensitivity rather than continuing model tuning.

If cheap KLT-derived models retain the benefit, prioritize them over dense image encoders.

## Deliverables

Produce:

- Reproducible production baseline.
- Matched displacement prediction dataset.
- Error and cross-correlation analysis.
- Common relative-displacement injection interface.
- Corrected clone-aware scheduling.
- Jacobian and observability checks.
- Oracle and synthetic-error fusion experiments.
- Actual network fusion results.
- A2 replacement and complementarity ablations.
- Independent confirmation results for promising frozen variants.
- Computational feasibility analysis.
- Accuracy–fuel Pareto frontier.
- Clear recommendation about whether to deploy, redesign or abandon the translation model.

Maintain machine-readable results, reproducible commands and an experiment log.

Clearly distinguish completed experiments from proposed work.

The primary research question is not whether the translation network predicts displacement accurately in isolation. It is whether its predictions provide useful information that our existing estimator does not already possess, and whether that information can be exploited under the competition's computational constraints.

Begin with the matched displacement analysis. Do not stop after producing another research proposal.