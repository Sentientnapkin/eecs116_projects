# Round 4 accuracy lane — MAX_DEPTH gate

## Current status

- Hypothesis: current SN MSCKF still triangulates feature tracks to 40 m. In the warehouse and forest panels, long paths and distant views coincide with saturated track counts and weak parallax. A lower triangulated-depth ceiling (one factor: `MAX_DEPTH=20`) may reduce poorly conditioned MSCKF rows in low-parallax views. Distant points can still constrain rotation, so the cutoff has a real information tradeoff and is only a gated experiment. A prior `MAX_DEPTH=80` test hurt, which motivates a lower-bound direction; no accuracy benefit is presumed.
- Exact current anchor baseline reproduction passed. Local build of the frozen anchor source and `snace6e1` flags produced SHA256 `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`.
- Evaluation uses the pinned `venv-viobench-9b1b079` and `research/wasm_eval.py`, not the teacher venv evaluator. The bounded pipeline is PID 1042277. It screens 18 each from room, warehouse and forest; if candidate paired mean delta is below −0.02 m, it runs a disjoint 18/class confirmation with scene separation for room/forest and episode separation for warehouse. Screen and confirmation episode overlap is asserted zero. No held-out test flights are used.
- Machine status: `status.json`; exact manifests: `manifests.json`; logs: `logs/r4_accuracy_pipeline.log`; completion marker: `DONE`. Per-flight WASM reports stay in `evals/` and are not for Git.

## Relevant independent evidence and limits

The current 12-flight root diagnostics show full orientation can dramatically reduce integrated velocity-oracle error, while true tilt alone is small. A heading-only control also reduced the residual substantially (room 0.0696, warehouse 0.1213, forest 0.1036 m versus estimated rotation 0.1446, 0.5203, 0.2400). These are diagnostic integrations, not MSCKF closed-loop results; lane hypothesis is therefore grounded in poor feature geometry, not an assumption that tilt explains the residual. See `research/round4_20261127/strong` and `research/four_direction_loop/reintegration_controls.py` for shared controls.

## Reproduction

```bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/round4_20261127/accuracy
python3 r4_accuracy_pipeline.py
```

The pipeline is finite and writes stage results atomically. Baseline source is `r4_accuracy_base_sn.c`; candidate source is `r4_accuracy_depth20.c`; isolated build helper is `r4_accuracy_mk.py`.
