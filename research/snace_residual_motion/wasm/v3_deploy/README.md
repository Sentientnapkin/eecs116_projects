# Standalone checkpoint probe

This is development scaffolding for the eventual selected v3 MLP, GRU, TCN, or set model; it does not select, embed, or promote a model. It exports checkpoint weights and train normalization to a static C header and compiles a zero-import inference module. It checks 96 synthetic inputs, including feature/prior masks and recurrent or TCN resets, against PyTorch and measures fuel for the inference call. It supports the v3 set model with budget 16 and masked mean/max pooling; uncertainty heads are not supported. Its cap is an explicit required argument and must match the checkpoint arguments if recorded. Schema is a v3 feature-schema JSON or an array of unique feature names in checkpoint order; verify its provenance separately if the checkpoint does not record names. A matching feature count alone does not establish schema identity.

Example (use the actual frozen training schema and lineage):

```
TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf \
  /data/backups/rganapa/Sebastian/venv-teacher/bin/python wasm/v3_deploy/check.py \
  /path/to/checkpoint.pt --schema /path/to/feature_names.json --cap 0.15 \
  --lineage stock-snace-vsc --out /tmp/unique-probe-directory
```

The output directory must not already exist. Reported synthetic fuel and parity do not establish integrated per-flight parity or peak frame fuel; those require the selected winner, embedded feature extraction and the gated val90 replay. The runtime requires `reset()` at each episode or temporal gap and expects finite raw features, 0/1 masks, four body-frame priors, and, for set models, 60 track slots in source order. The cap applies tanh then projects onto the specified residual-norm ball. It only returns a correction; the embedding must implement the approved post-A2 output-offset logic and coordinate transform.
