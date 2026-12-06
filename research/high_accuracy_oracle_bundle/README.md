# Matched high-accuracy oracle VAL diagnostic

`run.py` evaluates the existing disjoint public VAL `screen` and `confirm` pools, 24 flights each, against the same fixed clone policy as the prior exact-pair smoke (`AN_ACE=0`, `CLONE_EVERY=10`, `MAX_CLONES=8`). This policy differs from the adaptive frozen anchor, so comparisons are within this experiment. All arms use the same policy; the existing three-flight no-measurement identity gate compared this control to its uninstrumented same-policy baseline.

Arms are control; GT relative body translation; translation plus GT gravity direction; and translation plus gravity plus GT relative rotation. There is no absolute position measurement. Each event uses only the past/current GT endpoint, and is a zero-latency, inference-ineligible ideal-oracle diagnostic. Translation is 2 mm standard deviation (isotropic covariance 0.002² m²); gravity-direction residual standard deviation 0.02 (dimensionless vector, covariance 0.02²); relative rotation 0.002 rad (isotropic covariance 0.002² rad²); injected perturbations are zero. These tiny assumed errors characterize a high-accuracy ideal ceiling, not a model's achievable noise. Gravity updates occur every 10 frames from frame 0, and translation and relative rotation at the 119 exact (k-10,k) pairs from k=10 through 1190; no future frame is used.

Each successful result requires all 1200 frames, zero filled states, correct GT lookup, and (where applicable) exactly 119 accepted, non-skipped relative-translation events; gravity requires 120 accepted events and relative rotation requires 119 accepted exact age-10 events. `scores.json` includes these counters and every episode's unaligned ATE, horizontal and vertical RMSE, scene, and pair digest. The horizontal/vertical decomposition rotates camera-zero positional errors back to the dataset world frame, whose z axis is vertical. `status.json` records equal-flight means by arm and scene and error cases. Translation position is not injected: the oracle computes a finite relative displacement from GT endpoints.

The process writes per-flight atomic checkpoints and takes a lock. Resume after interruption with:

```bash
/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python -B research/high_accuracy_oracle_bundle/run.py
```

Maximum four evaluator workers, CPU only; cached public VAL zip files are read in place. No TEST, server, production source, or training is touched. The rotation branch is a local source copy that enforces exact reference frame rather than nearest clone; all other binaries are validated against the previous fixed-schedule receipts. The run aborts and records the error if any required gate fails; completed per-flight results are reused on resume.
