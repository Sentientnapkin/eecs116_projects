# Offline residual training

The manifest is JSON with `train` and `val` arrays of NPZ paths relative to the manifest. Declare assets and exclusions alongside it before fitting; train and validation must be asset-disjoint. The trainer checks duplicate shard paths, but cannot infer shared assets from filenames. Never include final test or confirmation assets in training. Normalization is computed exclusively from finite, unmasked training features and stored in the checkpoint. Feature ordering is the dataset manifest's responsibility.

Example (run after real disjoint shards exist):

```
/home/rganapa/miniforge3/envs/vjepa2/bin/python research/snace_residual_motion/learning/train.py --manifest /path/manifest.json --model-file research/snace_residual_motion/global_models/models.py --kind mlp --out /path/run --device cuda --epochs 5 --workers 8
```

Use `--resume` with the same manifest, kind, model options and output path to continue to the requested total epoch count. Checkpoints are replaced atomically once per completed epoch; random states and optimizer are saved. Set `--sequence-length` based on actual contiguous data; default 80 K5 intervals covers 20 seconds at 4 Hz. The loader requires exact exposure equality between adjacent endpoints and anchors. It splits at all gaps and never adds overlapping intervals. Short or irregular sequences can leave a horizon without valid samples; the report records null and zero count, not a fabricated estimate. Longer horizons are normalized by square root of duration relative to 0.25 seconds before robust loss; individual horizon terms receive equal weight when available. Fixed, nonoverlapping timestamp windows are used per sequence.

Reports are output-only displacement diagnostics, not full-flight ATE or closed-loop evaluation. Signed bias is per sampled sequence, not necessarily per flight; autocorrelation and low-frequency power are sequence-based. Uncertainty values are present only when a model outputs per-axis log standard deviation. `filter_adaptation` is a differentiable surrogate for a process-noise multiplier, not a verified filter replay or an independent sensor measurement. Track and image models require corresponding shards. No truth orientation is used as a deployment input.
