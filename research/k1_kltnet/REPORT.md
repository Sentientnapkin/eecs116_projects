# K1 KLTNet-lite learned sparse tracker: v0 offline, GATE FAIL -> killed (v1/v2 not built)
Code: prep.py (cache; GT-triangulated landmarks, E2 recipe, 320x240), k1lib.py (nets), train.py/train_b.py, evalk.py (E2 benchmark + death-cause + calibration), summ.py, twgrp.py, run_*.sh; results res/*.
Eval sets: val90 Forest+Warehouse (60) + p0b Forest pool (9) = "main" (69 flights, 1200 seeds each); 9 twin Rooms (3cc7/bffc/500bc groups, fate_groups.json); 22 val90 Rooms. Train: 140 train-split flights (50 fo/50 wa/40 ro), twins/val90/pool excluded. Baseline = E2 I320 klt (rel<0.6), reproduces E2 numbers exactly (.580/.374/.140/.054).
Model: stage 1 = 64x48 dense residual-flow net on gyro(GT-rot)-derotated prev frame (7x7 correlation, 26 M MACs/frame); stage 2 = 9x9 patch matching anchored to FIRST observation + previous frame (2 NCC maps over +-4 px, small CNN -> soft-argmax offset, 2x2 precision-Cholesky cov by NLL, validity logit), 2 iterations, 0.92 M MACs/track/iter.
## Results (survival at 1/2/5/10 s; median err px at survivors; death gate = GT reproj err > 3 px or self-drop)
| set | tracker | 1s | 2s | 5s | 10s | med err 5s | frac<1px 5s |
|---|---|---|---|---|---|---|---|
| main | base | .580 | .374 | .140 | .054 | 1.41 | .31 |
| main | K1 v0a thr .3 / .5 / .7 | .668/.659/.627 | .436/.429/.400 | .167/.163/.144 | .074/.071/.063 | 1.33/1.32/1.32 | .35/.35/.36 |
| main | K1 v0b (heavier drift aug, 24k steps) | .616 | .383 | .132 | .059 | 1.28 | .37 |
| twin rooms | base | .418 | .231 | .060 | .005 | 1.30 | .36 |
| twin rooms | K1 v0a .5 | .429 | .226 | .046 | .007 | 1.15 | .46 |
| val90 rooms | base / v0a .5 | .434/.428 | .241/.222 | .058/.048 | .021/.028 | 1.19/1.13 | .38/.42 |
Best ratio at 5 s: 1.19x (main, v0a); twins/rooms 0.77-0.83x; v0b 0.94x. Gate (>=1.5x at equal error) FAIL.
Stage 1 gives no signal: after derotation the residual translation flow is ~1 px at 320x240 (0.2 px at 64x48); trained residual == zero-prior error (1.05 vs 1.05 px). Global motion prior adds nothing here.
## Strong-corner drops (strong = top 30% seed min-eig, GT in FOV at 1 s; fractions of strong seeds lost within 1 s)
3cc7 twins: base self 0.146 + GT-err 0.514 (=0.66); K1 v0a .3: self 0.059 + err 0.617 (=0.68); .5: .126+.560; v0b .252+.472. Self-drops fall 40-60% (gate B's headline) but the lost tracks reappear as GT-error>3px deaths, so total loss is unchanged: no real gain. Main set: self .213->.060 but err .171->.235 (total .38->.30 at thr .5, the only real reduction, 22%).
Diagnostic: K1's err-deaths are confident (median validity .88, first-obs NCC .88, sigma .64 px, median error 3.3 px, <1% >10 px), i.e. appearance matches well a ~3 px off GT: the 3 px GT gate is dominated by GT-landmark/geometry noise (3cc7: 51% of strong baseline seeds exceed 3 px within 1 s). With gate 6 px: base twin 5 s .060->.157, K1 .133 (K1 no better); main25 .136 vs .204 (1.5x, but surviving median err 2.51 vs 2.14, i.e. not at equal error). The benchmark cannot show a tracker gain on 3cc7 twins.
## Covariance calibration (alive and err<3 px; age bins 1-5/6-20/21-60/61+ frames; ideal mean Mahalanobis^2 = 2, 95% coverage = 0.95)
v0a: md2 3.6/5.9/7.4/8.0, cov95 .88/.73/.61/.55 (overconfident, worse with age); v0b: 3.0/4.4/5.4/5.4, cov95 .90/.80/.72/.69. Not calibrated (needs age-dependent inflation x1.5-2 in sigma).
## Verdict
Iterations used 2 of 3 (v0a, v0b + err-gate sensitivity). No gate met; learned anchored patch + learned cov gives at most +19% survival on Forest/Warehouse, nothing on Rooms, sub-pixel error only marginally better (frac<1px +4 to +10 pts). Consistent with E2: deaths are viewpoint/occlusion/GT noise, not tracker quality. v1 (filter oracle) not run. v2 MAC check: stage 1 26 M + ~60 tracks x 0.92 M x 2 iter = ~135 M MACs/frame vs ~4-5 M total fuel budget: >25x over even before int8; infeasible. Kill K1. Caveat: no closed-loop filter eval was done, so a gain via better covariances (not survival) is untested; the calibration numbers argue against it.
