# Fusion consistency round 2

All work here is diagnostic only. No training or live source changes were made.

## Findings

The cached relative-translation observation is `h = R_clone^T (p_current - p_clone)`. Its implemented Jacobian is `[skew(h), R_clone^T, -R_clone^T]` for right clone-attitude error and current/clone position errors. Numerical checks show a maximum finite-difference column error of `1.41e-9`; common translation and world-rotation gauge checks give `0` and `4.32e-16`. The nominal pose injection is right multiplicative. Clone augmentation copies the attitude and position covariance rows/columns, and oldest-clone marginalization drops that block while retaining the retained-state covariance/cross-covariance.

One consistency defect exists: the linear update changes covariance before `inject(dx)`, but after the right-multiplicative attitude injection no covariance reset is applied. The exact SO(3) right Jacobian reset is required for the current orientation, frame-zero orientation, and every clone attitude; it must transform cross-covariance rows and columns as well. The synthetic FD test of that reset has `3.73e-9` maximum error.

## Isolated reset experiment

`run_reset_diagnostic.py` applies exact `Jr(dx)` covariance reset after successful cached translation updates only. It captures all injected orientation deltas and logs their magnitudes. Reset-disabled controls reproduce the existing three ATE values exactly. The three-flight comparison is in `reset_comparison.json` and each arm has 119 exact events with no skips.

At assumed sigma 0.35m, reset changes mean ATE from 0.532080m to 0.498536m, against 0.449938m no-measurement control. At sigma 0.02m, reset changes mean ATE from 0.149909m to 0.151150m, against the same 0.449938m control. Thus the covariance reset fixes a real consistency defect but does not account for the weak-GT harm at sigma 0.35m. This diagnostic is not promoted.

## Synthetic checks

`synthetic_checks.py` and its output JSON cover finite-difference Jacobians, translation/yaw gauge invariance, Joseph-form PSD, a matched nonlinear one-step SO(3) EKF update, and the exact SO(3) covariance-reset Jacobian.
