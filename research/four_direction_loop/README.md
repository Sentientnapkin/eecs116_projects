# Four-direction VIO research loop

The current frozen deployable best remains SN `snace6e1`, SHA256
`1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`.
Reported server mean unaligned ATE: 0.4443728206485426 m; peak fuel: 4,032,692.
No hidden evaluator submissions are authorized by this research loop.

Read `BRIEF.md` for shared constraints and `CONTROLS.md` for oracle semantics.
The user permits billions of fuel for maximum accuracy. This changes deployment
budgets, not causality or experimental-quality requirements. There is no new
promoted best model yet.

## Current lanes and gates

1. **Current MSCKF accuracy:** source-matched baseline and one-factor MAX_DEPTH
   40→20 m test; stratified 54-flight screen, conditional episode-disjoint
   confirmation. Live files are in `research/round4_20261127/accuracy/` in this
   repository. Root corrected the stale CLI scoring argument and cluster-bootstrap
   multiplicity before accepting scores. A pass still requires scene-tail checks,
   broader development evaluation and replicates before promotion.
2. **Current solution fuel:** current-SN instrumentation, not old A160 profiles.
   Six flights (two per class), 400 frames each, passed exact pose/twist identity
   between original and instrumented execution. NS microsteps consumed no marked
   fuel on each flight's observed peak frame. Full component attribution and
   full-episode checks are next; this does not prove a universal fuel breakdown.
3. **Extreme cheap:** removing learned velocity while retaining the visual/filter
   frontend failed its matched 24-flight screen. Mean ATE delta +1.563185 m;
   peak increased from 3,852,083 to 4,220,276 fuel. Room/warehouse/forest ATEs
   changed from 0.2411/0.4278/0.6812 to 0.7611/2.3556/2.9229 m. No failed episodes.
   This specific ablation is rejected, not the entire cheap-architecture family.
4. **Maximum accuracy:** warehouse-inclusive velocity × tilt/orientation oracle
   attribution, followed by cached real K5 prediction-fusion diagnostics. The
   existing 0.185 m value is a ground-truth-velocity experiment, not a learned
   deployable system. Direct learned inference and actual WASM fuel remain later
   gates; cached lookup costs are not neural inference costs.

Live lanes 2–4 are in the sibling workspace:
`../gen3/research/round4_20261127/{fuel,cheap,strong,learned}/`.
Jobs use detached resumable scripts; agent activity is not needed while queued
compute runs. New ideation after finite queues finish requires another review.

## Shared new evidence

`zero_control.py` and `zero_control_result.json` establish numerical-zero ATE
for exact ground-truth output, with the correct episode-origin convention.
`reintegration_controls.py` and `reintegration_control_result.json` isolate
rotation sensitivity of oracle-velocity integration on 12 balanced flights.
Heading-only correction had more effect than tilt-only correction on this panel;
these are offline sensitivities, not closed-loop MSCKF ATE improvements.

The shared strong screen and confirmation each contain 8 flights per environment
class and have zero episode overlap. They DO share scenes: 2 forest, 1 room and
3 warehouse scene IDs overlap. Therefore confirmation is episode-disjoint, not an
unseen-environment validation. The audit is in the live workspace's
`panel_scene_audit.json`. Preserve this limitation in future reports.

The wider K5 model's 0.2375004292 m/s validation vector error is standalone.
Cached inputs trace to raw gyro rotations and specific-force preintegration;
GT supplies velocity labels. Explicit causal timestamp and C-input parity gates
still apply. Cache anchors are 0.25 s apart, not 0.05 s. K5 uses roughly 1 s of
context and first predicts the target at raw frame 20 under the common panel.

## Data and repository policy

Only methods, source, manifests, research evidence and Markdown should be uploaded.
Raw flights, frames, labels, checkpoints and compiled artifacts stay local or on
Hugging Face. The snapshot exporter was corrected to exclude future checkpoint
and compiled-artifact exports. Published history has not been rewritten.
The global local-dataset cap remains 600,000,000,000 bytes. Use bounded streaming,
no per-agent full dataset copies, and no access to the reserved test split.

## Warehouse-inclusive oracle screen checkpoint

The balanced 24-flight screen (8 per class, zero failures) produced:

| Intervention | Overall ATE | Room | Warehouse | Forest |
|---|---:|---:|---:|---:|
| Current baseline | 0.45003 | 0.24106 | 0.42781 | 0.68122 |
| GT velocity | 0.16989 | 0.08120 | 0.16238 | 0.26609 |
| GT velocity + tilt | 0.13841 | 0.06582 | 0.12988 | 0.21953 |
| GT velocity + full orientation constraints | 0.06715 | 0.04665 | 0.08011 | 0.07468 |

These are preliminary oracle screens, not learned inference. "Full orientation"
is the joint gravity-direction and initial-anchored relative-orientation EKF
measurement, with the assumptions in the live `strong/ORACLE_DESIGN.md`. The
velocity schedule is 0.5 s with assumed sigma 0.02 m/s and zero actual noise.
Tighter every-frame velocity/orientation constraints are a separate queued
ceiling experiment. They must not replace the existing arm definitions.

The K5 cached-fusion supplement screen did not improve downstream ATE. Removing
native SN inference also changes startup-prior and governor semantics, so the
first naive replacement/handover variants are confounded as model-quality tests.
A clean native-measurement-only handover gate is being prepared. Better standalone
velocity error is not sufficient for promotion. No new model is accepted yet.

The full 60-second six-flight fuel profile completed with tiny instrumentation
overhead. Unlike the first-20-second subset, one individual room-flight peak had
substantial neural work. The highest overall peak remained a non-neural frame.
Preserve this distinction; do not claim that no peak ever includes neural work.
