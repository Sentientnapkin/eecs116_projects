# Research and Implementation Task: Learned Residual Motion Estimation for snace_vsc

## Objective

Design, implement, train, and evaluate a new family of lightweight learned motion models specifically optimized to improve long-horizon trajectory accuracy of the production `snace_vsc` estimator.

We are moving beyond the epoch-74 standalone relative translation CNN. The previous experiments have established enough evidence to justify developing a new model with a more appropriate prediction target, training objective, temporal architecture and computational budget.

The ultimate objectives remain mean unaligned trajectory error and maximum per-frame WASM fuel.

Preserve the production `snace_vsc` build as the reference baseline.

## Existing evidence

Production `snace_vsc` achieves 0.391 m server mean ATE at 3.83M peak fuel.

The epoch-74 translation model has 683,475 parameters and consumes approximately 98.3M fuel per inference.

Its K5 predictions contain complementary information beyond production VIO:

- Held-out production displacement error: 5.90 cm.
- Network displacement error: 6.72 cm.
- Offline combined error: approximately 4.74 cm.

However, the short-window benefit does not translate reliably into long-horizon accuracy:

- A K5-optimized blend reduced 0.25-second error from 6.0 to 3.9 cm.
- The same blend increased 10-second error from 37.0 to 57.2 cm.
- Long-horizon optimization reduced the CNN weight from 32% to 6.5%.
- Output-only fusion tied baseline trajectory ATE.

The CNN improved a difficult warehouse trajectory substantially, including against randomized-direction controls, but did not consistently improve room and forest trajectories.

Constant velocity is a strong inexpensive motion predictor in calm motion:

- Low-gyro bin: constant velocity 4.6 cm versus production 6.3 cm.
- High-gyro bin: constant velocity 8.3 cm versus production 5.6 cm.

Depth research failed independent confirmation. Keep production metric depth disabled.

These findings motivate a model trained to correct the existing estimator, exploit cheap motion priors, and explicitly minimize accumulated motion error.

## Phase 1: Build the production residual dataset

Instrument the production-equivalent estimator and generate a causal training dataset.

Use the existing 9,682 training flights and 749 development-validation flights where appropriate. Preserve asset-level separation and exclude previously designated confirmation assets from training.

Start with a diverse 500–1,000-flight subset to validate the pipeline.

At candidate motion correction timestamps, collect available:

### State and motion features

- Production post-vision relative displacement.
- Pre-vision displacement.
- Constant-velocity displacement.
- Same-prior IMU propagation.
- A2 predictions and uncertainty.
- Integrated A2 displacement where causally available.
- Velocity, attitude and inertial bias estimates.
- Relevant covariance blocks or compact covariance summaries.
- Relative displacement uncertainty.
- Clone timestamps and spacing.
- IMU statistics.

### Visual frontend features

- Anchor and endpoint normalized feature coordinates.
- Gyro-compensated feature motion.
- Track age.
- Tracking residual.
- Angular parallax.
- Reprojection residual.
- Available triangulated depth.
- Triangulation reliability.
- Spatial feature coverage.
- Accepted and rejected track counts.

Only collect features available at the intended deployment timestamp.

Pay particular attention to post-vision, pre-A2 placement, which was the strongest translation policy on the difficult warehouse flight. Also preserve alternative timing for controlled comparisons.

If an A2 estimate is not yet available at this placement, do not leak it into the model.

### Labels

Generate accurate exposure-time ground-truth body poses using interpolation where supported.

Compute ground-truth relative body displacement and velocity targets.

Construct residual targets:

`residual = ground_truth_displacement - production_displacement`

Store contiguous sequences rather than independent shuffled pairs.

Support arbitrary retained-clone intervals, including K5 and variable horizons, but preserve actual duration and timestamps.

For the first models, prioritize a simple nonoverlapping K5 sequence representation or another representation that permits mathematically correct accumulation.

Do not sum overlapping displacement windows as though they were independent consecutive increments.

Validate coordinate conventions, timestamp alignment, label correctness, and instrumentation parity.

Store data efficiently using compact arrays or another suitable format. Avoid storing redundant raw images unless needed for an explicit architecture.

## Phase 2: Train several competing lightweight models

Do not assume one architecture will be optimal.

### Model A: Global residual MLP

Inputs are compact global estimator statistics and motion priors.

Predict:

- Three-dimensional displacement correction.
- Optionally three-dimensional velocity correction.
- Calibrated prediction uncertainty.

Start with approximately 3–10K parameters.

This establishes how much improvement can be obtained without additional visual inference.

### Model B: Adaptive mixture of motion experts

Use available motion estimates:

- Classical VIO.
- Constant velocity.
- IMU propagation.
- Integrated A2.

Train a small network to predict context-dependent combination weights.

Compare:

- Scalar mixture weights.
- Per-axis mixture weights.
- Mixture plus bounded learned residual.

Use physically consistent coordinate frames.

Investigate whether the model learns different weighting in calm motion, aggressive motion and weak visual geometry.

### Model C: Sparse KLT set encoder

Encode individual feature tracks using a shared lightweight MLP.

Aggregate feature representations using inexpensive operations such as masked mean, max or robust pooling.

Combine the aggregated representation with global estimator and motion features.

Predict displacement correction and uncertainty.

Compare feature budgets of 8, 16, 32 and 60.

Target approximately 5–25K parameters initially, while recognizing that actual fuel is more important than parameter count.

### Model D: Temporal residual network

Extend the strongest lightweight architecture with a small recurrent or causal temporal component.

Investigate:

- GRU hidden dimensions of 16, 32 and 64.
- Small causal temporal convolutions.
- Compact rolling statistics of previous innovations and motion estimates.

The objective is to capture persistent errors, motion changes, and temporal disagreement between estimation sources.

Keep the recurrent state causal. Reset it correctly at episode boundaries.

Target approximately 10–50K parameters initially.

### Model E: Lightweight visual augmentation

Only if the preceding models lack useful information, investigate adding a tiny image encoder or reusing features from A2.

Compare:

- Low-resolution grayscale input.
- Shared A2 representation.
- Cached image features.
- Sparse local image patches.

Do not immediately reproduce the expensive two-image CNN.

Use the epoch-74 model as an optional teacher, not as the sole training target. Its persistent long-horizon errors should not be inherited through unrestricted distillation.

## Phase 3: Train with multi-horizon trajectory losses

This is a critical requirement.

Do not train exclusively on independent K5 displacement loss.

Use contiguous sequences covering approximately 5–20 seconds.

For predictions expressed in the anchor body frame, transform displacement errors into a consistent frame before accumulation.

Define accumulated displacement errors over:

- 0.25 seconds.
- 0.5 seconds.
- 1 second.
- 2 seconds.
- 5 seconds.
- 10 seconds.

Train using weighted robust losses at multiple horizons.

Normalize losses appropriately so that longer horizons do not dominate simply due to their larger numerical scale.

Compare:

1. Local displacement loss only.
2. Local plus 1–2-second losses.
3. Local plus 1–5-second losses.
4. Local plus 1–10-second losses.
5. Explicit signed-bias penalties where justified.

Evaluate both ground-truth and estimated orientation transformations. Ground-truth orientation is permitted for supervision and diagnostics, never as a deployment input.

Investigate whether long-horizon training reduces temporal residual autocorrelation and low-frequency drift.

Do not encourage arbitrary smoothness that suppresses legitimate acceleration or direction changes.

## Phase 4: Learn reliability and uncertainty

Train models to predict calibrated per-axis uncertainty alongside the mean correction.

Start with a diagonal Gaussian prediction model and appropriate variance floors.

Compare:

- Mean regression followed by uncertainty calibration.
- Joint heteroscedastic regression.
- Simple empirical uncertainty models conditioned on motion and geometry.

Measure held-out calibration, prediction bias, temporal correlation and error coverage.

Because the network consumes existing estimator information, do not treat its predictions as independent external measurements without justification.

Prediction uncertainty alone is not sufficient to establish a statistically correct EKF update.

## Phase 5: Evaluate standalone information quality

For every model, report:

- 0.25-second endpoint error.
- 0.5, 1, 2, 5, 10 and 20-second accumulated displacement error.
- Flight-wide signed displacement bias.
- Horizontal and vertical error.
- Motion-direction error.
- Residual temporal autocorrelation.
- Low-frequency error power.
- Environment-specific accuracy.
- Performance in calm and aggressive motion.
- Performance under weak visual geometry.

Compare against:

- Production VIO.
- Constant velocity.
- IMU propagation.
- A2.
- Fixed offline motion combinations.
- Epoch-74 translation CNN.

Require held-out asset evaluation.

Select models using long-horizon accuracy and generalization rather than the best independent K5 endpoint error.

## Phase 6: Integrate promising learned corrections

Evaluate actual closed-loop trajectory behavior using the production estimator.

Compare a small number of justified integration methods:

- Conservative learned correction after vision and before A2.
- State-conditioned relative displacement correction.
- Restricted position/velocity correction with consistent covariance treatment.
- Adaptive weighting of existing motion estimates.
- Causal output-level correction.
- Learned adjustment of A2 or propagation behavior, if supported by diagnostics.

Avoid feeding a filter-derived prediction back into the same filter as an independent measurement.

For any learned update, derive how the correction interacts with existing covariance, state dependence, and previously consumed measurements.

Use matched-prior diagnostics to examine nominal state corrections and subsequent trajectory behavior.

Where useful, evaluate a zero-correction and magnitude-matched randomized control.

Preserve causality and previously emitted poses.

Investigate whether the model's prediction improves the intended state direction rather than merely causing favorable nonlinear perturbations.

## Phase 7: Closed-loop training and distribution shift

If a model performs well offline but loses performance in closed-loop fusion, investigate the distribution shift introduced by its own corrections.

Generate trajectories using the learned-correction estimator.

Collect new causal features and ground-truth residuals from these trajectories.

Retrain or fine-tune on a mixture of baseline and learned-correction state distributions.

Use a dataset-aggregation approach where appropriate.

Consider training a differentiable approximation of the motion correction and propagation process, but verify that it predicts behavior of the actual C estimator before relying on its gradients.

Do not prioritize differentiating through the complete MSCKF unless simpler supervised and rollout-based methods prove insufficient.

## Phase 8: Computational constraints

Treat fuel as an architectural constraint from the beginning.

Create representative C/WASM inference kernels early.

Measure actual fuel for:

- Global MLPs.
- Shared per-track MLPs.
- Feature aggregation.
- GRU updates.
- Temporal convolutions.
- Input preparation.

Initial engineering targets:

- Global MLP: less than 0.25M additional fuel.
- Sparse set model: less than 0.75M additional fuel.
- Recurrent model: approximately 1M additional fuel or less.

These are targets, not hard competition limits or measured estimates.

Adjust architecture size and feature count according to actual profiling.

Use existing frontend computations wherever possible.

Avoid dynamic memory allocation and unnecessarily expensive operations.

Only investigate quantization or more advanced optimization once useful model architectures are identified.

Measure maximum integrated frame fuel, not just standalone network inference or average fuel.

## Phase 9: Baselines and confirmation

In parallel with dataset preparation, complete the previously proposed frozen epoch-74 post-vision, pre-A2 experiment on the 48 development flights.

Report results with and without warehouse 9300313.

This establishes the strongest existing learned translation reference.

For new models, evaluate progressively:

1. Small representative development subset.
2. Existing 48-flight development panels.
3. Larger asset-disjoint development validation.
4. Frozen new-asset confirmation.

Do not tune on confirmation flights.

Report:

- Mean unaligned ATE.
- Median and tail ATE.
- Per-environment performance.
- Paired per-flight changes.
- Results excluding influential outlier flights.
- Asset-level confidence intervals.
- Peak and mean WASM fuel.

Maintain an accuracy–fuel Pareto frontier.

## Parallel agent organization

Use Terra agents where available.

Agent A: Build production instrumentation and residual sequence dataset.

Agent B: Implement and train global residual MLP and adaptive motion mixture.

Agent C: Implement sparse KLT set encoder and temporal residual architecture.

Agent D: Implement multi-horizon training losses and standardized evaluation.

Agent E: Benchmark representative C/WASM inference kernels and establish computational budgets.

Agent F: Complete the frozen epoch-74 reference experiment and prepare closed-loop integration infrastructure.

Coordinate interfaces before parallel implementation. Reuse cached baseline runs and datasets.

Each agent should own a disjoint experimental directory and avoid redundant repository inspection.

Return concise numerical results, implementation paths, commands and limitations.

## Research priorities

Our goal is not to make another model that predicts individual displacement windows well.

Our goal is to develop a lightweight estimator-aware model that reduces persistent motion error and full-flight trajectory drift.

Prioritize:

1. Correct causal data generation.
2. Learning residual errors rather than complete motion from scratch.
3. Multi-horizon training objectives.
4. Reuse of existing estimator information.
5. Temporal consistency.
6. Actual closed-loop ATE.
7. Actual maximum WASM fuel.

Begin implementing the dataset pipeline and lightweight model baselines immediately.

Do not stop after producing a design document.

Train real models, evaluate them, and use the results to determine which architecture and integration mechanism should be pursued further.

Preserve production `snace_vsc` until a new candidate demonstrates a better accuracy–fuel tradeoff.