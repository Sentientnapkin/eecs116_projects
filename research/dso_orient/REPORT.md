# dso_orient REPORT (v0, CLOSED)
Code: dso.py (numpy DSO-style sparse direct BA: 8-px pattern, per-KF inverse-depth points scanned from past frames, affine a,b, gyro-preint + bias RW factors, Schur GN/LM, marginalisation prior), sweep.py, yawtab.py, gen_tab.py, yrbuild.py, score.py. Base sf80 (YR harness patched into tav_s2.c; YR=0 control).
## Yaw error (deg, abs yaw about gravity at 30/60 s, median / mean over flights)
| | w13 30 s | w13 60 s | rest26 60 s | Room 60 s |
|--|--|--|--|--|
| sf80 (rep0) | 1.08 / 1.28 | 1.70 / 1.98 | 1.77 / 2.13 | 1.11 / 2.01 |
| DPVO (M1) | 0.36 | 0.45 | - | - |
| A: deployable (filter positions fixed, 56 pts) | 3.84 / 10.9 | 2.55 / 17.9 | 2.71 / 18.0 | 2.26 / 12.7 |
| O: ORACLE GT positions (100 pts) | 0.85 / 6.1 | 0.46 / 7.3 | - | - |
## YR injection (abs full, sf80, 3 reps, unaligned ATE)
ctl Room 0.257 / w13 0.965 / rest26 0.575. A (sigma 50 mrad): 0.378 / 1.560 / 0.838 (worse). O (sigma 10 mrad): 0.257 (not in table) / 3.485 / 0.575 (worse; catastrophic BA flights not gated).
## Findings
- Tracking against the last 1-2 KFs only, plus per-pair residual trimming (mean |r|<25), was needed; older-KF points poison tracking. Free translation (monocular, or filter-relative prior, even initialised at GT) is unstable (rotation errors 5-100 deg).
- With GT positions, the joint multi-KF BA does pin yaw: 0.4-0.7 deg at 60 s on 3 of 4 flights, median 0.46 deg on w13 (gate-level), but 30-40% of flights diverge. So rotation-translation coupling is the limiter: filter relative translation (5-10 cm/KF) leaks ~5 mrad/KF into rotation, a random walk (~3 deg at 60 s). Deployable translation is not accurate enough.
- Gate: FAIL (deployable w13 60 s median 2.55 deg vs 0.85; injection worse on w13 and rest26). Track closed.
- Fuel estimate (numpy flop count): tracking ~4 M/frame + BA/scan amortised ~5-6 M/frame, so ~10 M/frame, far above 1.5 M. Not measured in wasm.
Files: out/{A,O}, tabs/, logs/, done/.
