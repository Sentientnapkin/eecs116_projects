# Fixed pilot checkpoint: image-input sensitivity audit

## Scope and reproducibility

This is a separate, read-only inference audit of the existing Stage 2 pilot checkpoint, not a new training run or model-selection exercise. It uses all **11,448 rows from the same 24 frozen VAL flights** (5,724 K5 and 5,724 K10), with checkpoint epoch 12 and **8,579** parameters. SHA256 values for the checkpoint, fixed manifest, metadata receipt, and all 24 VAL shards were checked against the pilot provenance records. Checkpoint-to-manifest binding also passed. The model ran on CPU with one Torch thread, batch size 256; inference completed in 16.6 seconds.

The pilot's image arrays and auxiliary features were loaded without refitting or modifying scalers (there are no fitted scalers in the checkpoint path). The auxiliary inputs stayed identical within each example across conditions. Train-mean masking used a train-only scalar intensity of 118.6355/255, computed as the equal-flight average of each TRAIN flight's mean cached image intensity.

## Results

Errors and prediction responses are equal-weighted across flights; K5 and K10 are reported separately. Prediction response is the norm of the perturbed prediction minus the normal-input prediction, in meters. Error change is perturbed minus normal error.

| Input condition | Mean error | K5 error | K10 error | Mean response | P50 / P90 / P95 / P99 response | Error change |
|---|---:|---:|---:|---:|---|---:|
| Normal cached images | 0.4416 m | 0.2986 m | 0.5853 m | — | — | — |
| Zero image mask | 0.4573 m | 0.3151 m | 0.6000 m | 0.1474 m | 0.1261 / 0.2678 / 0.3185 / 0.4312 m | +0.0156 m |
| Train-mean image mask | 0.4549 m | 0.3125 m | 0.5980 m | 0.1367 m | 0.1200 / 0.2403 / 0.2917 / 0.4044 m | +0.0133 m |
| Swap the two endpoint images | 0.4880 m | 0.3431 m | 0.6335 m | 0.1669 m | 0.1360 / 0.3153 / 0.4001 / 0.6763 m | +0.0464 m |
| Replace pair with another VAL flight's pair | 0.4729 m | 0.3297 m | 0.6168 m | 0.1771 m | 0.1521 / 0.3172 / 0.3861 / 0.5559 m | +0.0313 m |

The prediction does respond to the visual inputs. Mean response ranges from 0.1367 m for the mean mask to 0.1771 m for another flight's image pair, and pair swapping produces the largest mean error increase among these perturbations (+0.0464 m). However, the zero and mean masks increase mean error by only 0.013–0.016 m while changing predictions by about 0.14 m. On this validation set, that is **modest image sensitivity**, not evidence that the model uses image measurements strongly or robustly. The model can still be relying substantially on its auxiliary IMU and timing inputs.

## Limits

The perturbations are input perturbations, not physically consistent counterfactual trajectories. Masked images are out-of-distribution inputs, so their error changes are not measurements of model quality on an OOD test set. Responses establish sensitivity to pixel inputs, not causal physical observability. Replacing pairs across flights is also not a matched physical comparison. VAL was used by the declared early-stopping rule and remains a development holdout, not an untouched benchmark. This diagnostic is for interpreting the pilot/full-run result; it does not choose a model or trigger a training decision.

Run from the repository root with:

```bash
/data/backups/rganapa/Sebastian/venv-teacher/bin/python -B research/stage2_translation_full/pilot_vision_audit/audit.py
```

The full per-flight and provenance results are in `results.json`.
