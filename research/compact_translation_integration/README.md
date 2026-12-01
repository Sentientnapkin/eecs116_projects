# Live relative translation in r2 MSCKF

The candidate runs the trained 15,647-parameter epoch-20 translation CNN inside
the regular VIOBench `step` ABI. Both builds keep the A2 velocity anchor and use
fixed clone spacing. The default is five frames (K5). The candidate stores the
older camera image, integrates delivered raw gyro and accumulates IMU moments
through the ending exposure, and constructs the five image planes and 19
auxiliaries used in training. It converts the network output into meters using
the checkpoint's normalization.

The update compares the predicted body-origin displacement with
`R_clone.T @ (p_current - p_clone)`. It uses the exact older exposure timestamp,
the existing three-row EKF measurement Jacobian, a fixed diagnostic 0.35 m
measurement standard deviation, and an innovation gate of 11.345 for three
degrees of freedom. This first version computes inference in one ending frame.
The `LIVE_RT` diagnostics report timestamps, displacement and update status.
Measured step fuel includes the diagnostic logging.

From the repository root:

```sh
python research/compact_translation_integration/build.py
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/compact_translation_integration/check.py smoke
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/compact_translation_integration/check.py screen --detach
```

The smoke compares live WASM predictions with offline PyTorch predictions from
recorded input pairs. The screen uses 24 frozen local development flights
disjoint by episode ID from compact training and model selection. Both arms run
the full evaluator with identical clone spacing. The screen verifies the exact
pair sequence, complete trajectories, and update outcomes. The evaluator
records unaligned camera ATE and whole-frame fuel. Reports are written under
`k5/screen/` and a rerun reuses completed flight reports for the same binary.

## K5 release check

The recorded 61-frame smoke matched PyTorch within 9.69 µm per displacement
component. All 12 factors found their exact clones and were accepted.

| 24 local flights | Mean unaligned ATE | Maximum frame fuel |
| --- | ---: | ---: |
| Same-policy factor off | 0.493154 m | 3,223,532 |
| Live compact CNN factor | 0.523126 m | 16,610,592 |

All 48 trajectories completed with zero filled states. The live build found
and accepted all 5,736 scheduled factors. ATE improved on 10 of 24 flights.
Mean paired ATE changes were +0.1070 m in forests, −0.0194 m in rooms, and
+0.0023 m in warehouses. Keep this configuration experimental. The measured
fuel includes inference, preprocessing, the filter and factor diagnostics.

## Visual fallback builds

The support trigger runs the K5 CNN when fewer than ten live point tracks
have observations at both endpoint clones. The visual trigger also runs
inference if fewer than half of those tracks move at least 1.5 pixels after
gyro derotation at the 320×240 guest resolution. Thresholds are fixed across
scenes. Both keep the same A2 anchor, MSCKF settings, and factor covariance.
The WASM still captures each K5 boundary as a potential anchor for the next
pair. It skips the CNN and displacement update on strong-vision windows.

```sh
python research/compact_translation_integration/build.py --fallbacks
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/compact_translation_integration/check.py screen --fallbacks --workers 6 --detach
```

The evaluator reuses reports for the original two binaries and checks the
trace of every fallback decision against the inference and update that
followed. The comparison is saved to `k5/screen/fallback_summary.json`.

| Screen build | Mean ATE | Mean fuel/frame | Peak fuel/frame | Inferences |
| --- | ---: | ---: | ---: | ---: |
| Factor off | 0.493 m | 1.86M | 3.22M | 0 |
| Always on | 0.523 m | 4.53M | 16.61M | 5,736 |
| Support fallback | 0.464 m | 2.42M | 16.45M | 614 |
| Support or parallax fallback | 0.424 m | 2.73M | 16.37M | 1,366 |

On the separate confirmation panel, support or parallax averaged 0.631 m at
16.50M peak fuel against 0.639 m at 3.20M for the control. Forest ATE rose by
0.118 m while rooms and warehouses improved by 0.100 m and 0.041 m. The
confirmation command is the screen command above with `--confirm` added.
Its output is under `k5/confirm/`.
