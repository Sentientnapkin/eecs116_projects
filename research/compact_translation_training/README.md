# Compact translation training

`train.py` trains the deployable `MeasurementCNN('translation')` on the 512-flight manifest, evaluating on its original frozen 24 validation flights. It uses the existing `training.py` preprocessing, train-only normalization and normalized Smooth L1 loss for both K5 and K10; best checkpoint selection uses flight-weighted K5 error. The first CPU invocation has a 3 epoch target and a 3600-second wall limit; restart the same command to resume from its atomic checkpoint, including mid-epoch sampler position and optimizer state. Four CPU threads are used. The status file records progress. No TEST data is read.

The raw `artifacts/weights_last.pt` and (after validation) `artifacts/weights_best.pt` are compatible with `python research/compact_measurement_cnn/verify.py --task translation --checkpoint ... --output-dir ...`. These weights consume the exact preprocessed five-channel image and 19 normalized auxiliaries; the output needs the label mean/std in `artifacts/provenance.json` to recover body displacement in meters. The file records hashes of the normalization checkpoint, manifest, preprocessing and model source. WASM verification checks the neural network only, not the upstream preprocessing or output scaling.

## Larger GPU run

`launch_gpu.py` freezes 3,072 flights by retaining the original 512 and adding
available translation-prep shards through a deterministic round-robin by scene
type. The snapshot contains 1,451 forest, 1,451 room, and 170 warehouse flights.
The frozen 24 validation flights and existing train-only normalization remain
the same. The trainer warm-starts from the CPU best weights with a fresh
optimizer, batch size 512, and a target of 20 epochs on GPU 3. All paths refer
to existing shards. The run automatically exports and verifies its best
checkpoint in WASM after training.

```sh
/data/backups/rganapa/Sebastian/venv-teacher/bin/python research/compact_translation_training/launch_gpu.py
python research/pipeline_status.py
```

The launcher writes logs, the immutable snapshot, and checkpoints to
`artifacts_gpu3072/`. Reissue the launcher command to resume that snapshot
from the latest checkpoint after interruption. A GPU lease prevents duplicate
trainers using this launcher.
