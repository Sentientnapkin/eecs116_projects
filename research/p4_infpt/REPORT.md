# P4 infinity-point rotation update (INF_PT, default 0) — gate NOT passed, stopped before val90
Source: var.c = p1a_spikes/srcs/cal40_r0.c; var_inf.c adds inf_rows() (nuisance unit direction, rows only on clone orientations,
2n-2 rows after 2-col null-space, chi2 gate, INF_MAX=20/build_rows). Used where triangulate() fails (and optionally INF_D). Governor: rows are
already charged at plan time (2m-3 per taken feature, incl. failed ones), so no extra charge; fuel not measured beyond pool peaks (unchanged class).
Base rebuild sha base_r0 = 618d1b9c716d49d6 (== cal40_r0). base_r1 198103532b2258c7, r2 28bbbaf7203532e6.
Pool: p0b_forest_oracle/pool (39: w13 + rest26). Rep noise of base alone: all 0.722/0.787/0.803 (rep0 is NOT reliable to ~0.04).
| config | reps | w13 | rest26 | all39 |
|---|---|---|---|---|
| base | 3 | 1.156 | 0.577 | 0.770 |
| v0 s15_d0 (SIG 1.5x) | 1 | 1.266 | 0.664 | 0.865 |
| v0 s20_d0 / s30_d0 | 1 | 1.309/1.325 | 0.670/0.592 | 0.883/0.837 |
| v0 +INF_D=20 (s15/s20/s30) | 1 | 1.400/1.442/1.794 | 0.790/0.832/0.899 | 0.993/1.035/1.197 |
| v1 DMIN (parallax-noise f*dp/DMIN) 60/150/400/1000 | 1 | 1.175/1.250/1.239/1.248 | 0.618/0.675/0.684/0.640 | 0.80-0.87 |
| null (SIGF=300) | 1 | 1.193 | 0.604 | 0.800 (null ~ base within rep noise) |
| v1 DMIN=60 | 3 | 1.123 | 0.645 | 0.804 |
| v1 a2: SIG1.5 DMIN60 ANG2deg | 3 | 1.105 | 0.632 | 0.789 |
| v1 a1: SIG2 DMIN200 ANG1deg | 3 | 1.123 | 0.642 | 0.802 |
Findings: pure-rotation assumption is violated in Forest (finite-depth trees; triangulation failures include near/outlier tracks), so v0 hurts a lot.
With parallax-noise inflation + ray-angle gate, w13 improves 2.6-4.4% (a2 best) but rest26 worsens ~10%; overall worse. Gate (forest -3%, rest26 not worse) fails.
Not run: val90/val749, fuel staggering (v2). Possible v2 idea: enable only when yaw-uncertainty/online w13-like regime detected (zero-fuel classifier).
Repro: bld.sh (GOVB=4.0e6 SRC=var_inf.c ./bld.sh NAME "P1A_CAL=1 INF_PT=1 INF_SIGF=1.5 INF_DMIN=60 INF_ANG=2"), pe.sh NAME, summ.py (venv-teacher python).
