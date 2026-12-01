# Round 5 efficient accuracy review

Frozen anchor: SN `snace6e1`, SHA256 `1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8`.
No candidate or confirm job launched: history audit found no justified, bounded new source change across the three assigned lanes.

## Current MSCKF accuracy

`MAX_DEPTH=20` is the sole recent factor test. Its matched 54-flight screen gave mean ATE delta +0.03530 m; room +0.10425, warehouse -0.04909, forest +0.05074. Reject; do not confirm. Larger-clone tests already failed confirmation or were inconclusive, and depth/observation/governor sweeps are not a next step. Accuracy lane stagnates pending a new causal measurement/model signal.

## Fuel

The six-flight, 1200-frame profile passed identity and overhead gates. MSCKF build/update is the largest mean component (41.9%) and dominates the overall peak; KLT 16.0%, pyramid 9.5%, neural 3.4% mean, with one room peak containing neural work. Effective exact helpers are already enabled; `F_REUSE` is inactive with `ITER_UPD=1`. `EDGE=0` reduced peak 7.6% but regressed paired mean ATE +0.0632 m (warehouse +0.1654), so reject. No remaining exact-kernel target has evidence for a new bounded win. Fuel lane stagnates pending a measured profiling hotspot with an unused exact optimization.

## Extreme cheap

The matched `LC_ENABLE=0` 24-flight screen regressed mean ATE +1.5632 m and raised peak fuel 3.852M→4.220M; every scene regressed. The earlier cheap/goats and clone-cut paths are also negative. This closes removal/starvation routes. A new rotation-aware causal measurement paired with current learned anchors is the strongest plausible next model gate, but its rotation labels/parity are being prepared elsewhere and the actual measurement does not yet exist. Do not build a new VIO frontend in this lane.

## Next gate (conditional; no run until inputs exist)

Use the independently prepared local rotation-oracle/label work as a model gate: first verify causal timestamps, camera-frame convention, target alignment and held-out episode separation; then train/evaluate only a bounded rotation head against the frozen labels. Require an offline parity/residual gate on room, warehouse and forest before any C/WASM integration. If that passes, integrate as an additive measurement while preserving learned anchors, prove disabled-path byte identity against the frozen anchor, and run matched baseline/candidate screen with failure, scene-tail and actual peak-fuel reporting. Only a screen pass earns episode-disjoint confirmation; do not use hidden evaluation or holdout 745. Shared GT tilt/orientation and zero-ATE results remain attribution controls, never candidate data.

No detached job was warranted by this audit; there is no PID. Evidence pointers: `research/round4_20261127/accuracy/{NOTES.md,status.json}`, and sibling `gen3/research/round4_20261127/{fuel/STATUS.md,fuel/fullprof_1200_summary.json,fuel/edgeoff_screen.json,cheap/STATUS.md,cheap/screen_result.json}`.
