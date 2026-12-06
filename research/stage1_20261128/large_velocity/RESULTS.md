# Larger existing velocity CNN at unrestricted frequency

## Result

Built the existing A160ft CNN into the pinned Stage 1 source, then ran K=5
sliding inference synchronously at every camera endpoint (period 1). The
predeclared matched control uses the same model and source with period 10.
Both preserve the existing filter, priors, startup path, clones, gyro settings,
TC monitor behavior and velocity update. No training or new labels were used.

| Arm | 24-flight mean ATE | Paired delta vs pinned SN baseline | Peak fuel/frame | Completed net windows per flight |
|---|---:|---:|---:|---:|
| Pinned SN baseline (period 10) | 0.4500 m | — | 3.85 M | existing run |
| A160ft period 1 | 0.5918 m | +0.1418 m | 13.22 M | 1,195 |
| A160ft period 10 | 0.4233 m | -0.0267 m | 12.34 M | 120–121 |

Class means (baseline / A160ft p1 / A160ft p10) were forest 0.681 / 0.754 /
0.599 m, room 0.241 / 0.278 / 0.252 m, and warehouse 0.428 / 0.743 /
0.418 m. The direct p1-minus-p10 paired delta was +0.1685 m (SD 0.3015 m).
Mean per-flight p95 fuel was 3.03 M / 11.96 M / 11.12 M respectively.

The period 1 unrestricted-frequency arm regressed on the frozen 24-flight
screen, despite completing every requested inference. The period 10 A160ft
control was 0.0267 m better than the pinned SN baseline on this screen; the
paired-delta standard deviation is 0.1284 m, so this is not evidence of a
reliable improvement. These episodes share scenes with other Stage 1 work and
do not establish unseen-scene generalization. Do not promote the period 1 arm.

Pilot one-per-class means were baseline 0.3185 m, A160ft period 1 0.4086 m,
period 10 0.3813 m. This was not used to stop the screen because each arm
completed valid outputs and every requested window applied one update.

## Model, inputs, and integration

- Existing checkpoint: `gen3/agents/netv2/runs/A160ft/best.pt`, SHA-256
  `b620023743d9b42d08232bc7962c9fb26ef4339ef3a3d5dbf50d117caea9c866`.
- 105,292 parameters, about 1.8 M MACs. Inputs are a gyro-derotated pair of
  grayscale images at 64×48, a validity mask, two coordinate channels, and a
  19-element IMU/intrinsics vector. Four stride-2 conv blocks use widths
  16/24/32/48; an MLP produces 12 outputs (two 3-D velocity means and
  log-variances).
- The raw RGB source is 640×480 at 20 Hz. The evaluator supplies the pinned
  host's 320×240 RGB input; the existing NS preprocessing converts and
  derotates this through 128×96 before the CNN's 64×48 pool. The six-frame ring
  stores raw RGB, cumulative raw-gyro rotation and integrated acceleration,
  IMU means, and input timestamps.
- Float generated-C network parity passed on 32 valid cached input pairs:
  max absolute delta 1.31e-6 for means and 1.91e-6 for log-variance. See
  `parity.json`.
- The pinned SN baseline host was previously rebuilt from the same immutable
  `base_sn.c` and flags with exact WASM identity, SHA-256
  `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`.
  This task uses that artifact as the baseline; source normalization is also
  asserted for both large candidate arms.
- First deployed window, forest episode `s3v3va-fo-9300457`: frame 0 at
  0.045 s paired with frame 5 at 0.295 s; endpoint arrival, target, and
  synchronous completion were all 0.295 s; one velocity update applied.
  Camera-to-body transform is copied into `input_audit.json` from that
  episode's `T_imu_cam` calibration. The receipt also hashes the six source
  camera files. This records actual input timing and extrinsics; no future
  frame or ground truth enters the prediction.
- Governor bypass was explicit (`GOV_FREE_DET=1`) so all 97 large-network
  microsteps ran at each due endpoint. Evaluator fuel was measured: p1 peak
  13.22 M per frame. No governor estimate is treated as measured fuel.

## Reproduction

- `make_large.py PERIOD` derives the source from immutable
  `gen3/agents/anchors/base_sn.c` and splices only A160ft's generated tensor
  block plus the frequency scheduler. It does not use the historical Ze0
  backend or WASM.
- `build_large.py PERIOD` builds period 1 or 10 isolated WASMs under `builds/`.
- `run_eval.py` freezes status atomically, caps evaluation workers at two,
  checks each pilot inference trace for launch/completion, then evaluates the
  24-flight pool. Use `/data/backups/rganapa/Sebastian/venv-teacher/bin/python`.
- `status.json`, `parity.json`, and `input_audit.json` preserve hashes,
  completion counts, fuel and provenance. No holdout, hidden evaluation,
  submission artifact, or commit was touched.
- `audit_source.py` confirms both staged candidate sources normalize exactly
  to the pinned `base_sn.c` after removing only the generated velocity tensor
  swap and new frequency scheduler; `source_audit.json` records the hashes.
- `summarize.py` recalculates paired and class metrics from the frozen score
  rows and verifies all launch/completion counts match.
