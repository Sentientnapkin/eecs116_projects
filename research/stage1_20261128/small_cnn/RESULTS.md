# Stage 1 small-CNN audit

## Outcome

Completed the isolated A2_L2 weight-swap comparison against immutable `snace6e1`. Baseline source and flags rebuilt to the exact recorded WASM hash. The A2_L2 export passed numerical parity and a complete one-flight-per-class pilot, followed by the bounded 24-episode screen. This screen is mixed by scene class and slightly worse overall; it does not support promoting A2_L2.

No earlier A2_L2 in-filter ATE evaluation was found in the smallnet/anchor research logs or result files. The prior available evidence was its training validation only: best epoch 72, direct validation all 0.328462 (fast 0.415797); this is not an ATE result.

## Lineage and audit

- `A2_L2` checkpoint: `gen3/agents/smallnet/runs/A2_L2/best.pt`, SHA256 `86db99d7d324399140a81ca6838b910905018436ce555f9ce259149d1c567c43`.
- Architecture: conv widths 8/16/24/32; pre=lo; 64x48; cin=5; hid=128; 801,888 MACs; 67,604 parameters. It initializes from `A2_Lkd/best.pt` and fine-tunes 80 epochs on `trainall4` (9,682 flights), best epoch 72.
- The source's existing A2_kd generated block was compared with an independent generator output; all generated code matched after normalizing the differing absolute/relative path comment.
- Rebuilding `/data/backups/rganapa/Sebastian/gen3/agents/anchors/base_sn.c` with its exact recorded flags produced SHA256 `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`, identical to `snace6e1`.
- Variant source swaps only the generated weights/schedule and corresponding measured `sn_costtab`; host source, scheduler, and all flags remain fixed. WASM SHA256: `b8a90b008c9e73f728ee5f4670b82714512338e8dd464eff98b22799700007dd`.

## Parity and cost

On 32 valid frame-pair inputs from the checkpoint validation cache, generated float C versus PyTorch had max absolute delta `3.67e-6` in mu and `9.06e-6` in log variance. q16 had max absolute delta `0.0136` in mu and `0.0159` in log variance (within the 0.02 audit tolerance used for this run). Logs are `logs/parity_float.log` and `logs/parity_q16.log`.

Actual WASM `snbench` q16 measurement: gray 213k fuel; nine microsteps totaling 1.014M fuel (largest 193k). The governor gray charge remains 234,300 and the per-step cost table uses the measured values multiplied by the existing 1.1 margin. In the episode screen, peak and p95 fuel remained close to baseline.

## Matched evaluation

Pool: frozen round4 strong 24-flight screen (8 forest, 8 room, 8 warehouse); episodes are disjoint but share scenes, so this does not establish unseen-scene generalization. Pilot used one episode from each class and all six reports (baseline and A2_L2) completed without errors. The pilot had mixed outcomes: forest 0.318 vs 0.569, room 0.251 vs 0.260, warehouse 0.386 vs 0.376 ATE (baseline vs variant). Since outputs were complete and valid, the contract's 24-flight screen gate passed.

| Class | n | Baseline ATE | A2_L2 ATE | Paired delta | Max peak fuel baseline → A2_L2 |
|---|---:|---:|---:|---:|---:|
| Forest | 8 | 0.6812 | 0.7400 | +0.0587 | 3.62M → 3.65M |
| Room | 8 | 0.2411 | 0.2846 | +0.0435 | 3.82M → 3.83M |
| Warehouse | 8 | 0.4278 | 0.3777 | -0.0501 | 3.85M → 3.82M |
| **Overall** | **24** | **0.4500** | **0.4674** | **+0.0174** | — |

All 48 full-screen episode reports were complete with no failures. Paired delta SD across episodes was 0.1775 m. Mean p95 fuel per class changed by less than 0.012M. Report JSONs: `evals/screen/baseline-1a169f28/scores.json` and `evals/screen/A2_L2-b8a90b00/scores.json`.

## Artifacts

- `status.json`: hashes, parity gate, pilot and screen status/metrics.
- `audit_build.py`: source identity, block identity, swap and isolated build.
- `run_eval.py`: cached/resumable pilot then screen, two workers maximum.
- `s1cnn_A2_L2.c`, `builds/`: isolated variant source and WASM.
