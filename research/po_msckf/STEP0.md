# STEP 0 - yaw-leak forensic (13 worst Forest + 22 val90 Rooms, g38d100, 1 rep, 20 Hz, 60 s flights)
Method: tav.c patched with TD_DUMP (po_msckf/mk_td.py -> tav_td.c; TD_DUMP=0 rebuild is bit-identical, sha 706dac8a; TD_DUMP=1 estimate.tum identical to m1_g38_r0 on checked flights). Per frame it logs b_g, sigma(b_gz), sigma(theta), and the per-update change of world rotation / b_g split visual-MSCKF vs other. Offline (step0/ana.py, summ.py): yaw error = gravity-axis component of Log(R_est R_gt^T); DPVO = causal latest-keyframe pose logged by M1 (dpvo_win); raw gyro integration from GT start orientation with (a) constant true initial b_g, (b) g38 estimated b_g(t) / b_g(0), (c) oracle smooth truth b_g(t) (gen_tab LS bias, +-5 s smoothing, which also absorbs part of the gyro-noise realisation, so it is an optimistic oracle), (d) cubic fit of truth bias. Plots: yaw_err.png, bgz.png. Raw numbers: summary.txt.

## Tables (mean |yaw err|, deg)


forest (n=13): flight duration median 60.0s
| t(s) | g38 | dpvo | gyro+bg_true0 | gyro+bg_smooth11s(oracle incl. noise) | gyro+g38bg(t) | gyro+g38bg0 | gyro+bg_cubic(t) |
|---|---|---|---|---|---|---|---|
| 5 | 0.86 | 0.18 | 0.13 | 0.18 | 1.52 | 2.39 | 0.29 |
| 10 | 0.97 | 0.20 | 0.69 | 0.27 | 2.17 | 4.58 | 0.29 |
| 20 | 1.62 | 0.26 | 1.77 | 0.33 | 3.28 | 9.29 | 0.55 |
| 30 | 1.58 | 0.36 | 2.77 | 0.26 | 3.74 | 14.32 | 0.36 |
| mean | 1.56 | 0.31 | 3.21 | 0.30 | 3.44 | 14.59 | 0.40 |
| final | 2.36 | 0.46 | 8.19 | 0.28 | 5.28 | 30.54 | 0.23 |

room (n=22): flight duration median 60.0s
| t(s) | g38 | dpvo | gyro+bg_true0 | gyro+bg_smooth11s(oracle incl. noise) | gyro+g38bg(t) | gyro+g38bg0 | gyro+bg_cubic(t) |
|---|---|---|---|---|---|---|---|
| 5 | 1.20 | 1.99 | 0.20 | 0.25 | 1.70 | 3.20 | 0.26 |
| 10 | 1.27 | 5.63 | 0.87 | 0.31 | 2.46 | 6.43 | 0.39 |
| 20 | 1.60 | 5.95 | 2.35 | 0.39 | 3.22 | 12.42 | 0.50 |
| 30 | 1.75 | 5.58 | 3.98 | 0.54 | 3.87 | 18.23 | 0.59 |

| mean | 1.57 | 7.56 | 4.15 | 0.41 | 3.52 | 18.45 | 0.49 |
| final | 1.93 | 11.25 | 9.50 | 0.59 | 4.62 | 37.19 | 0.60 |

## (2a) b_gz (about gravity axis, body frame) estimated vs truth
forest: |bgz err| vs CUBIC truth: mean 2.64 mrad/s
forest: |bgz err| first 1s 7.37 mrad/s, mean 2.68, last 3s 2.05; truth bgz range 8.54; filter sigma_bgz final 1.85 mrad/s
room: |bgz err| vs CUBIC truth: mean 2.56 mrad/s
room: |bgz err| first 1s 11.70 mrad/s, mean 2.74, last 3s 1.94; truth bgz range 8.16; filter sigma_bgz final 1.95 mrad/s

## (2b) do updates move yaw / b_gz toward truth?  cum. toward-truth fraction of |motion| (sum -sign(err)*d / sum|d|); net yaw correction sum (deg) toward truth
forest visual MSCKF: yaw toward-truth fraction +0.109, net toward-truth +7.82 deg, total |motion| 71.04 deg
forest other (IMU pseudo/net/ZUPT): yaw toward-truth fraction -0.045, net toward-truth -0.21 deg, total |motion| 4.43 deg
forest visual b_gz updates: toward-truth fraction +0.131, net +22.835 mrad/s, total |motion| 175.426 mrad/s
forest other b_gz updates: toward-truth fraction +0.027, net +1.455 mrad/s, total |motion| 13.293 mrad/s
room visual MSCKF: yaw toward-truth fraction +0.134, net toward-truth +7.91 deg, total |motion| 59.69 deg
room other (IMU pseudo/net/ZUPT): yaw toward-truth fraction +0.115, net toward-truth +0.54 deg, total |motion| 5.38 deg
room visual b_gz updates: toward-truth fraction +0.161, net +23.259 mrad/s, total |motion| 144.567 mrad/s
room other b_gz updates: toward-truth fraction +0.118, net +2.810 mrad/s, total |motion| 14.960 mrad/s

## (2c) yaw-error growth: fit mean d(yaw err)/dt (deg/min) per source
forest: g38 -1.98  dpvo +0.29  gyro+true bg(t) +0.00  gyro+g38 bg(t) -0.11  gyro+true bg0 +1.31  (abs mean of per-flight slopes: g38 2.75)
room: g38 -0.24  dpvo -7.34  gyro+true bg(t) -0.23  gyro+g38 bg(t) -2.72  gyro+true bg0 -3.04  (abs mean of per-flight slopes: g38 1.70)

## (2d) filter yaw sigma (body z, deg) vs actual |yaw err| (deg), mean over flight
forest: sigma_yaw 0.68, |err| 1.56, ratio rms(err/sigma) 2.67; pure-gyro ARW (0.07 rad/s/sample@200Hz) 1-sigma at 30s 1.55 deg, 60s 2.20 deg
room: sigma_yaw 0.67, |err| 1.57, ratio rms(err/sigma) 2.92; pure-gyro ARW (0.07 rad/s/sample@200Hz) 1-sigma at 30s 1.55 deg, 60s 2.20 deg

## (3) DPVO window span (s): {"forest": {"median_span_s": 8.90000057220459, "p10": 6.0, "p90": 14.050000190734863, "median_nkf": 24.0}, "room": {"median_span_s": 4.150000095367432, "p10": 2.75, "p90": 5.75, "median_nkf": 24.0}}
## Findings
1. g38d100 yaw error: Forest 0.9 deg @10 s, 1.6 deg @30 s, 2.4 deg final; Rooms 1.2/1.75/1.9. DPVO (causal) Forest 0.2/0.36/0.46 deg, i.e. 4-5x better; DPVO is bad in Rooms (5-11 deg, relies on the M1-Y glitch/chi2 gate there).
2. Raw gyro integration is not the culprit by itself but is what the filter degrades to: gyro + g38's own b_g(t) drifts to 3.4 deg mean (5.3 final) in Forest; gyro + constant initial true b_g 3.2 (8.2 final); gyro + smooth true b_g(t) 0.3-0.5 deg. So yaw error ~ integral of b_g error: b_g (about gravity) is estimated to ~2.6 mrad/s mean error (sigma_bgz final 1.9, truth range over a flight 8.5 mrad/s from the random walk). 2.6 mrad/s x 60 s = 9 deg if left uncorrected.
3. The visual updates do pull yaw toward truth (g38 1.6 deg << gyro+g38 bias 3.4 deg) but weakly and noisily: of total yaw motion injected by visual MSCKF updates (71 deg Forest / 60 deg Rooms per 60 s flight) only 11-13 % is net toward truth (net +7.8 deg); same for b_gz (13-16 % toward truth). The rest is jitter that cancels. Filter is 2.7-2.9x over-confident in yaw (rms err/sigma_yaw), yaw sigma 0.68 deg vs error 1.6.
4. Co-visibility: g38 clone window = 6 clones x 4 frames = 1.2 s. DPVO (PATCH_LIFETIME 13 keyframes, OPTIMIZATION_WINDOW 10, REMOVAL_WINDOW 22, motion-thresholded keyframes) retains keyframes spanning median 8.9 s (p10 6.0, p90 14.1) in Forest and 4.2 s (2.8-5.8) in Rooms; patches live ~13 keyframes ~ 4.8 s Forest / 2.2 s Rooms, and optimisation window 10 keyframes ~ 3.7 / 1.7 s. i.e. DPVO couples rotation over 3-9 s vs 1.2 s, with keyframes thinned to motion rather than time.
## Verdict / routing
The leak is gyro-bias (b_gz) / absolute-yaw estimation: 1.2 s windows give relative rotation over 1.2 s only, which constrains b_g with sigma ~ 1/(T sqrt(N)) per window but the visual yaw updates are 89 % noise. Needs longer-baseline rotation/bias information (DPVO-like 4-9 s coupling), not better point triangulation. Track A therefore prioritises: (i) extending the effective coupling length (pose-only constraints over sparse long-lived clones; v0 quick probe: CLONE_EVERY 8/12 and MAX_CLONES 10 window-length builds), (ii) b_gz process-noise / over-confidence correction (yaw 2.7x overconfident), (iii) OC-MSCKF yaw-observability preservation. Track B (absolute Manhattan VP orientation) proceeds in parallel for Rooms/Warehouse. No naive pairwise chain.
