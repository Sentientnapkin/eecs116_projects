# snace_vsc val90 forensics (82 flights: 30 forest, 22 room, 30 warehouse)

No model trained, CPU only, nothing under raw/test or confirm_manifest touched. All scripts are in this directory (d1.py ... d5.py, run_d3v.sh, run_d4v3.sh). Venv: `venv/` (numpy, scipy, sklearn, lightgbm). Production source is `v3_src` (instrumented, parity-checked: 48/48 closed-loop dev flights reproduce production ATE to 1e-9 m).

Reproduction: `venv/bin/python d1.py` (needs venv-viobench-9b1b079 python for D1 since it reads episodes; d1.py was run with `/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python`), `d2.py`, `d3.py`, `run_d3v.sh && d3v.py`, `d5.py`, `run_d4v3.sh && d4.py && d4s.py`. Outputs: d1.json d2.json d3.json d3v.json d4.json d4_summary.json d5.json.

## D1 Error decomposition (runs/val90_prod vs GT; per-flight RMSE averaged per env, metres)

Gravity axis = world z (GT z-range 6 m forest / 1.4 m room, plausible). Yaw-only = rotation about z through the origin (c0), fitted by LS on XY; yaw+T adds a free 3-D translation.

| env | ATE (unaligned) | yaw-only | yaw+T | SE(3) | Sim(3) | Sim(3) scale | horiz XY | vert Z | Z share of sq. err |
|---|---|---|---|---|---|---|---|---|---|
| forest | 0.700 | 0.633 | 0.380 | 0.359 | 0.333 | 0.997 | 0.606 | 0.300 | 22% |
| room | 0.280 | 0.259 | 0.159 | 0.158 | 0.155 | 0.994 | 0.271 | 0.064 | 7% |
| warehouse | 0.552 | 0.455 | 0.318 | 0.305 | 0.287 | 1.003 | 0.518 | 0.168 | 14% |
| all | 0.533 | 0.467 | 0.298 | 0.285 | 0.268 | 0.998 | 0.484 | 0.188 | 15% |

Time structure (means over flights):

| env | first-3 s share of sq. err | RMS err in first 3 s | err at t=3 s | ATE t>3 s (raw) | ATE t>3 s after subtracting e(3 s) | RMS err in 6 equal time bins (10 s each) | tilt err @3 s (deg) | mean abs yaw err (deg) |
|---|---|---|---|---|---|---|---|---|
| forest | 1.5% | 0.295 | 0.408 | 0.713 | 0.788 | .35 .48 .64 .72 .81 .89 | 0.91 | 1.3 |
| room | 6.3% | 0.217 | 0.143 | 0.279 | 0.273 | .22 .24 .27 .28 .29 .29 | 0.90 | 2.3 |
| warehouse | 1.2% | 0.192 | 0.254 | 0.564 | 0.610 | .29 .39 .54 .59 .63 .65 | 0.71 | 0.8 |
| all | 2.6% | 0.236 | 0.281 | 0.542 | 0.585 | pooled log-log slope vs t = 0.32 | 0.83 | 1.4 |

Verdict. The error is not scale: Sim(3) scale is 0.998 (std 0.016 over flights) and Sim(3) only improves 0.533 to 0.268. It is not a global yaw: yaw-only alignment gives just 0.467. The big drop (0.467 to 0.298) comes from allowing a translation offset, i.e. the error is a slowly varying positional wander, largely horizontal (85% of squared error), with vertical 22% in forest. The first 3 s hold only 2.6% of squared error, and subtracting e(3 s) makes t>3 s slightly worse (0.585 vs 0.542), so there is no persistent startup offset. But the error is already 0.2 to 0.3 m RMS within the first 3 s and 0.22 m for room in the first 10 s, then room is flat (0.22 to 0.29): for room, most of the ATE is an early error that never corrects. Forest/warehouse grow sub-linearly (slope 0.32 in log-log, far below the 0.5 of a random walk), reaching 0.65 to 0.89 m in the last 10 s. Tilt error at 3 s is about 0.8 deg and yaw error about 1.4 deg mean abs.

## D2 Observability audit (health_v3 shards, train 374 / val 79 after twin exclusion; leak_check clean: 374 flights, 0 twins)

Horizon h = 4h consecutive K5 windows; target = sum over the horizon of (gt - post-A2 estimate) displacement in the body frame of the horizon start. Features = mean, last and std of the 53 global features over the horizon, plus summed post and CV displacement (and norms) in the start body frame and time in flight. Ridge (alpha by 4-fold group CV on train) and LightGBM (300 trees). Train windows stride H/2, val non-overlapping. CIs = 200 flight-bootstrap resamples.

| horizon | n train / val | model | R2 e_x / e_y / e_z | mean cos(pred,true) | mag R2 | mag Spearman (95% CI) |
|---|---|---|---|---|---|---|
| 1 s | 44132 / 4661 | ridge | .38 / .34 / .37 | 0.48 | 0.46 | 0.61 (.57-.64) |
| 1 s | | LightGBM | .28 / .26 / .26 | 0.40 | 0.49 | 0.64 (.60-.67) |
| 5 s | 8228 / 869 | ridge | .07 / .00 / .10 | 0.15 | 0.35 | 0.57 (.49-.64) |
| 5 s | | LightGBM | .00 / -.02 / .00 | 0.05 | 0.38 | 0.60 (.50-.66) |
| 10 s | 3740 / 395 | ridge | -.03 / .01 / -.05 | 0.03 | 0.37 | 0.62 (.50-.70) |
| 10 s | | LightGBM | -.03 / -.03 / -.03 | 0.07 | 0.37 | 0.59 (.46-.68) |
| 20 s | 1496 / 158 | ridge | -.03 / .00 / .00 | 0.05 | 0.25 | 0.55 (.36-.66) |
| 20 s | | LightGBM | -.08 / -.01 / -.03 | 0.02 | 0.29 | 0.60 (.43-.71) |

Verdict. Yes: the features rank error magnitude (Spearman 0.55 to 0.64, R2 0.25 to 0.49 at every horizon; Pm position SD alone gives Spearman 0.34 to 0.56) but carry essentially no sign information beyond 1 s: signed R2 is at or below zero from 10 s up (bootstrap CI of mean R2 includes 0 or is negative) and about 0.03 at 5 s (ridge CI [0.004, 0.08]). The 1 s signed R2 of 0.3 to 0.4 is likely error proportional to displacement (scale-like, since summed prior displacement is a feature) and vanishes as horizons grow. Caveat: val n is small at 10 and 20 s (395 and 158 windows) and magnitude R2 may partly reflect motion size.

## D3 A2 error spectrum

Note: the original DS_POST logs were not retained, so I re-ran the instrumented v3 wasm on the 82 val90 flights (run_d3v.sh; output in d3v3/) for velocity, and used the health_v3 shards (post-A2 slot 0 vs pre-A2 slot 2) for per-window displacement. "Pre" = state after vision, "post" = after the remaining A2 work in the same frame. Window = K5 (0.25 s). Terciles of win_used: low <= 6, mid 6-9, high > 9.

Fraction of windows where ||post - GT|| < ||pre - GT||:

| env | displacement: frac post better | RMS post / pre (cm per 0.25 s) | velocity: frac windows changed by A2 | velocity: frac better given changed | vel RMS post / pre (m/s) |
|---|---|---|---|---|---|
| forest | 0.594 | 9.0 / 9.6 | 9.2% | 0.65 | 0.213 / 0.222 |
| room | 0.694 | 7.5 / 9.1 | 7.3% | 0.58 | 0.289 / 0.297 |
| warehouse | 0.556 | 8.1 / 8.4 | 4.0% | 0.58 | 0.156 / 0.165 |
| all | 0.607 | 8.3 / 9.0 | 6.8% | 0.61 | 0.219 / 0.227 |
| low win_used | 0.622 | 8.3 / 9.5 | 8.2% | 0.62 | 0.255 / 0.272 |
| mid | 0.593 | 8.3 / 8.8 | 7.0% | 0.60 | 0.196 / 0.197 |
| high | 0.600 | 8.2 / 8.6 | 4.7% | 0.63 | 0.187 / 0.187 |

A2 post-state velocity error (body-frame, m/s), signed mean and persistence (vector autocorrelation of per-update error, update = 0.25 s):

| env | signed mean x / y / z | ||mean|| | bias energy share (pooled / per-flight) | autocorr lag 1 / 4 / 8 / 20 / 40 | displacement-error autocorr lag 1 / 4 / 8 / 20 / 40 |
|---|---|---|---|---|---|
| forest | -.010 / -.006 / -.013 | 0.017 | 0.6% / 3.9% | .90 .59 .30 .00 .01 | .08 .01 -.04 -.01 .00 |
| room | .001 / -.002 / -.008 | 0.008 | 0.1% / 1.7% | .82 .32 .02 -.07 .00 | .03 -.03 -.02 -.01 .00 |
| warehouse | .004 / -.003 / -.003 | 0.006 | 0.2% / 5.4% | .87 .56 .31 .04 -.01 | .05 -.01 -.02 -.01 .00 |
| all | -.002 / -.004 / -.008 | 0.009 | 0.2% / 3.9% | .87 .51 .23 -.01 .00 | .06 -.01 -.02 -.01 .00 |

Also: A2's own correction (post - pre velocity) has autocorrelation about 0 at all lags (it is not itself a persistent pull). Spearman of |vel err| with Pm vel SD is 0.32, with speed 0.21, with win_used -0.10.

Verdict. A2 is not biased: signed mean velocity error is under 0.02 m/s per env, below 1% of error energy pooled, and the velocity error decorrelates in about 2 s (autocorr 0.5 at 1 s, 0 at 5 s). It helps modestly and fairly uniformly: post beats pre in 61% of displacement windows (RMS 8.3 vs 9.0 cm, -8%), best in room (69%), weakest in warehouse (56%), with no strong dependence on visual health (62% / 59% / 60% across win_used terciles). Position-increment errors are near white (autocorr lag 1 about 0.06), so the ATE is accumulated near-white per-window noise with sub-random-walk growth (D1), not a bias A2 can be blamed for. Closed-loop A2 ablation (research/final_accum/a2_ablation.tsv, 82 flights, mean ATE): off 0.567, 0.25x 0.523, 0.5x 0.552, 1.0x 0.533. Paired 1.0x - off = -0.034 (SE 0.018); 0.25x - 1.0x = -0.011 (SE 0.022). Per-flight paired std is 0.16 to 0.20 m, so the ablation is mostly chaotic flight-level variation and non-monotonic in gain (0.5x worse than both 0.25x and 1.0x); only the A2 on vs off difference is borderline-significant (1.9 SE).

## D4 Epoch-74 post-mortem (48 dev closed-loop flights, host-injected cached CNN factors; 16 per env)

Instrumented v3 wasm re-run on the same 48 zips for win_used / track age / Pm SDs (run_d4v3.sh). Per-second intervention = magnitude of the change in (p_cnn - p_prod) during each second. Spearman is averaged over flights.

| group | n | ATE prod | ATE cnn | cnn better | top-10% seconds share of squared intervention | Spearman: intervention vs win_used / track age / Pm pos SD / Pm vel SD / accepted events | Spearman: per-second delta sq. error vs win_used / age / Pm pos SD / Pm vel SD |
|---|---|---|---|---|---|---|---|
| forest | 16 | 0.699 | 0.708 | 7 | 0.41 | .02 / .08 / .13 / .25 / .01 | .00 / -.09 / .09 / -.13 |
| room | 16 | 0.293 | 0.287 | 6 | 0.47 | -.14 / .06 / .27 / .32 / -.03 | .05 / -.04 / -.09 / -.08 |
| warehouse | 16 | 0.696 | 0.702 | 7 | 0.40 | .08 / .04 / .19 / .28 / -.02 | .01 / -.07 / .11 / -.07 |
| warehouse 9300313 only | 1 | 1.962 | 1.282 | yes | 0.49 | .02 / -.23 / -.23 / .38 / -.24 | .03 / .02 / -.56 / .17 |
| all 48 | 48 | 0.563 | 0.566 | 20 | 0.43 | -.01 / .06 / .20 / .29 / -.01 | .02 / -.07 / .04 / -.09 |

Displacement error decomposition (pooled over all 48 flights; non-overlapping windows; body frame at window start; bias share = unbiased estimate of ||mean error||^2 / MSE, negative = zero):

| horizon | RMS error prod / cnn (cm) | bias share prod / cnn | LS scale prod / cnn | mean ||d_est|| / ||d_gt|| prod / cnn | zero-mean variance share |
|---|---|---|---|---|---|
| 1 s | 17.8 / 17.1 | <0 / <0 (-0.6% / -0.4%) | 0.998 / 0.997 | 1.011 / 1.009 | ~100% |
| 5 s | 35.4 / 33.8 | <0 / <0 | 0.999 / 0.998 | 1.003 / 1.002 | ~100% |
| 10 s | 44.8 / 45.1 | <0 / <0 | 0.996 / 0.996 | 1.001 / 1.001 | ~100% |

Per env 5 s / 10 s RMS (prod -> cnn): forest 42.3 -> 41.8 / 51.5 -> 52.7; room 24.2 -> 21.6 / 26.0 -> 24.7; warehouse 37.4 -> 34.9 / 52.0 -> 52.0. Excluding 9300313 warehouse gets worse at 5 s and 10 s (33.8 -> 34.5, 45.7 -> 51.2 cm).

Verdict. The CNN gain on 9300313 is event-driven: prod error there rises in a burst at about t = 21 to 27 s (per-second squared-error delta goes from about -1.3 to -4.9 m^2 and stays near -2.2 afterwards), so the CNN is better in 100% of seconds but the benefit is one correction of a prod failure, while elsewhere interventions are small noise-like steps (top-10% seconds hold about 43% of intervention energy, versus 10% if uniform, so they are bursty but not a few spikes; per-second sign of the effect is a coin flip: CNN better in 47% of seconds on average). Intervention size correlates with filter uncertainty (Pm vel SD 0.29, Pm pos SD 0.20) but not with win_used (-0.01) or track age (0.06), and the per-second benefit has no correlation (|rho| < 0.1) with any health proxy. The CNN error is pure zero-mean variance with no scale or bias error (scale 0.996 to 1.00), so it adds independent noise comparable to prod rather than fixing a systematic error. Caveat: this was cached-K5 host injection, not in-wasm inference.

## What to target next

| finding | consequence |
|---|---|
| Sim(3) scale 0.998, CNN/prod scale 0.996 to 1.00 at 1/5/10 s | Scale drift is not a lever. Do not spend on scale fixes. |
| Yaw-only alignment barely helps (0.533 to 0.467); no constant startup offset (t>3 s offset-removed ATE is worse); yet error is already 0.2 to 0.3 m in the first 3 s and room is flat from the first 10 s | Initialisation matters only for room (and the first 10 s generally): target the first 0 to 10 s (startup velocity / tilt, about 0.8 deg tilt, 1.4 deg yaw) rather than a global attitude fix. Forest and warehouse errors are growing wander (0.35 to 0.89 m), not init. |
| Signed R2 about 0 beyond 5 s (only 0.3 to 0.4 at 1 s, probably scale-proportional), magnitude Spearman 0.55 to 0.64 | Retire signed multi-second correction heads. Use health / Pm SD features for gating or noise scaling (predict how much to trust, not which way to go). |
| A2 is unbiased (<0.02 m/s mean, ~2 s decorrelation), helps 61% of windows by 8% RMS; ablation 0.25x vs 1.0x differ by 0.011 +/- 0.022 | A2 gate/retrain is low expected value: no bias to remove, effect size inside noise. At most test a 0.25x A2 gain with a larger paired sample. |
| Epoch-74 CNN: zero-mean variance only, no scale or bias; gain concentrated in one failure event | A K5 relative-translation CNN cannot fix drift. The only large win is on rare failure bursts (9300313), so a detector that fires when prod enters a bad burst (Pm vel SD is the best proxy found, rho about 0.3) could route to a correction. |
| Per-window position-increment errors are near white but ATE grows slower than a random walk (0.53 vs 0.87 predicted from white increments) | Errors are partly self-correcting, so improving per-window precision (more informative measurements, e.g. Model E motion features) lowers ATE roughly in proportion; A2-style post-processing alone will not. Verdict for Model E: A2 is good but misses motion variance, so Model E (better motion measurement) is the supported next target. |
