# Local depth update screen

These are three previously used local validation episodes, not holdout data. Each row is 1200-frame unaligned position RMSE in metres from paired lockstep sensor playback. The same arm's off trajectory is identical across exact and CNN screens. Depth rendering and CNN inference run on the host and are excluded from fuel. Oracle maps are sharp 128×96 rasterized optical-axis Z, not exact tracked-point correspondences; nearest-neighbour sampling can cross surfaces.

| source | episode | off | seed | weak recovery | log-Z row |
|---|---|---:|---:|---:|---:|
| exact | forest 9300452 | 1.442 | 0.934 | 1.442 | 0.923 |
| exact | room 9300005 | 0.205 | 0.235 | 0.205 | 0.257 |
| exact | warehouse 9300300 | 0.802 | 0.436 | 0.802 | 0.422 |
| CNN | forest 9300452 | 1.442 | 1.310 | 1.442 | 1.047 |
| CNN | room 9300005 | 0.205 | 0.257 | 0.205 | 0.453 |
| CNN | warehouse 9300300 | 0.802 | 0.591 | 0.802 | 0.435 |

Forest and warehouse trajectories change in seed and row arms. Weak-only trajectories exactly match off for each of the six screens; absent intervention counters, this does not distinguish never finding a weak track from unsuccessful recovery. The large room CNN regression rules out an unconditional deployment recommendation. The checkpoint's training membership is not established; an independent matched holdout and inference cost remain unmeasured. No startup policy was selected.

On warehouse, mode 0's evaluator `estimate.tum` hash equals production control exactly across all 1200 frames; mode 3 with depth invalidated also matches the control trajectory to 5e-8 m (the control file is rounded). `check_math.py` reports maximum central-difference error 2.99e-10 and gauge residual 2.78e-16. Those tests do not validate scene correspondence or network calibration. See `screen/{exact,cnn}/.../result.json` for cache and module hashes and peak filter fuel. `screen.py`, `build.sh`, and provider scripts reproduce the runs; `exact_screen_passed.json` records the decision to explore CNN after mixed oracle outcomes.
