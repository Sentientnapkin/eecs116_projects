# Room RPE forensics (2026-12-01)
Base: cal40 TA_MODE=0 GOV_B=4e6 (p1a_spikes/srcs/cal40_r0.c) + instrumentation (dump.c via mkdump.py; RF_* switches default OFF). No twin_members_v2.json existed; flights chosen from val749 rooms (299) by cal40 local RPE: 24 highest (members.json hi, RPE 0.31-0.78, ATE mean 0.92) + 10 lowest-RPE controls (ctl, ATE 0.13) + 19 val90 rooms (pool_all, 53 flights). Per-frame dump (D lines): |w|, live/lost, gov used/rows, KLT calls/fail/err/bound/nonconv/iters/shift, update NIS/gate, state std, out state. Analysis: ana.py, stat1-3.py, tex.py.

## What breaks the trajectory
- GT angular rate does NOT explain high RPE: Spearman(RPE, |w| mean/p90/max) = 0.11/0.10/0.04; |w| in top-5% jump windows 0.90 vs 0.98 rad/s in the bottom 60%; hi vs ctl flights mean gyro 0.99 vs 0.94.
- Dominant cause = feature starvation (texture-limited track births): hi flights mean live tracks 15.6 (40% of frames <8) vs 52.4 ctl (0.6% <8). Spearman(ATE, live) -0.81; (ATE, frac live<8) +0.84. 1-s windows with live<8: 29% of windows, 57% of position-jump J^2 (live 25+: 12%); J grows from 0.06 m (live>=40) to 0.34 m (live<8), jump is both along-track (|par| 0.39) and cross-track (0.30): IMU drift between sparse updates, rows/frame 3 vs 14.
- Starvation is image-limited: fraction of 32x40 cells containing a Shi-Tomasi corner >= DETECT_MIN_SCORE(1000) predicts live count (Spearman 0.95; ceiling hi 13.6 vs measured 15.6; ctl 45 vs 52). Threshold 100 lifts the hi ceiling to 24.5. Exposure/gray-std correlate (exposure vs live -0.54, gray std vs ATE -0.61).
- Turns do matter a little through texture: within-flight live falls ~30%/(rad/s) of |w| (event study: live 26 -> 20 at turn onset, J only 0.21 -> 0.25), i.e. blur lowers corner scores, not KLT failure.

## Hypotheses (numbers; local pool_all 3-rep means, ATE m: hi24 / ctl10 / val90 rooms)
base 0.908/0.117/0.225
1 gyro noise x(1+k|w|) k=0.5/1.0: 0.965/0.114/0.219, 1.028/0.122/0.227 -> worse (hi +0.06/+0.12).
2 KLT: fail 5.8% vs 4.3% (top vs rest), nonconv 8.6 vs 10.2%, mean shift 0.9 px, track life 25.2 vs 25.4 frames hi vs ctl: not the cause. KLT_ITERS 10: 0.981/0.122/0.223 (worse). (GT-projection oracle not built: no evidence of KLT failure to bound.)
3 chi2 gating at update level ~0.0-0.1% rejects; lost-track backlog ~0; tri-reject counters (tc_att/tri) read 0 in this build (starved features rarely reach them): no signal; not separately tested.
4 governor starvation: GOV_B=1e9 (unlimited) 0.925/0.110/0.210 (peak 10.5 M): no gain on hi; nlost backlog ~0.
5 blur: acts via corner score (above), not KLT.
Texture oracle/fix (DETECT_MIN_SCORE): 250: 0.820/0.118/0.224; 100: 0.742/0.111/0.200; 50: 0.744/0.120/0.185; 25: 0.739/0.129/0.193; 1 (any corner): 0.708/0.128/0.223. Adding KLT_MIN_EIG 0.5: 0.726/0.111/0.208 (ds50). Adaptive (thr 100 only when live<30 / <20): 0.764/0.112/0.216 and 0.844/0.108/0.186 - not better than global.

## Fix candidate DETECT_MIN_SCORE=100 (build builds/ds100_r{0,1,2}; zero extra fuel, 1 constant)
val749 3-rep (PIXEL_STD 0.6/0.606/0.594), mean ATE: base 0.4596 -> ds100 0.4386 (paired -0.021 +-0.006); room 0.3325 -> 0.2781 (-0.054 +-0.009); warehouse 0.460 -> 0.472 (+0.012 +-0.012, noise); forest 0.649 -> 0.637 (-0.012 +-0.011). ds50: 0.4433 (room -0.052, forest +0.001). Peak fuel unchanged (5.95 M vs 6.11/5.86/5.79 base, same cal40 TA0 schedule). Caveat: base here is TA0 (server Forest safe); val749 only, not twin; 1-2 outlier flights per rep >3 m at ds100/ds50 vs 0 base (warehouse 9300377 +1.29, 9300403 +0.93): check tail on twin_72 before submit.
Files: dump.c, builds/{dump,base,ds*,ad*,gn*,it10,gov9}_r*, score.py/score.json/score_flights.json, ana_{hi,ctl}.json, flight_tab via stat3.py.

## Follow-up: downstream gate audit on g38d100 settings (tav.c source -> fate.c, RF_FATE=1, DETECT_MIN_SCORE=25 to see weak corners; 9 twin flights: 500bc twins 9300058/283/051, bffc twins 9300006/142/213, 3cc7 twins 9302335/9300209/9300218)
Per-corner fate by birth Shi-Tomasi score (fate.py, fate_out.txt). Survival >=1/5/20 frames, MSCKF rows per birth, main death reason:
- score 25-50: 2-4/1-2/~1%, 0.12-0.17 rows/birth; 96-98% die at the KLT "no texture" gate (template min-eigenvalue < KLT_MIN_EIG*64 at L0) on the first track step.
- 50-100: 4-7/2-4/0-2%, 0.14-0.37 rows; 93-96% min-eig deaths.
- 100-300: 12-21/6-12/2-5% (3cc7 twins 20/9/3%), 0.45-1.07 rows; 80-88% min-eig.
- 300-1000: 41-56/20-28/7-11%; 1.6-2.6 rows; min-eig 40-56%, FB/out-of-image 21-31%.
- >=1000: 76-80/42-48/17-25%; rows/birth 500bc 4.5, bffc 6.4, 3cc7 2.4; deaths mostly border (33-43%) and FB check (36-44%); KLT err gate (KLT_MAX_ERR) 19% on 3cc7 twins vs 5-6% on 500bc/bffc.
- Triangulation/parallax rejects are negligible (<=1% of attempts); chi2 gate 0; min-obs rejects 0. So the weak-corner discard is the KLT min-eigenvalue gate at first track step (not parallax/triangulation/chi2). 3cc7 twins: 2x more weak births (23k vs 9-11k) but 50% fewer rows per strong birth and a higher KLT-error death rate: scene is low-contrast/blurred, not just threshold limited.
## Sweep (g38d100 base, 3 reps, pool_fd = 9 twins + 22 val90 rooms; mean ATE m; 3cc7 twins / 500bc / bffc / val90 rooms)
g100 0.270/0.250/0.349/0.239 | g50 0.317/0.227/0.291/0.267 | g25 0.352/0.253/0.329/0.228 | KLT_MIN_EIG 1.0 (+d100) 0.309/0.277/0.324/0.236 | d50+eig0.5 0.301/0.146/0.290/0.249 | d25+eig0.25 0.341/0.227/0.243/0.217 | d100+KLT_IMAXERR 40 0.280/0.263/0.305/0.249 | d50+eig0.5+err40 0.318/0.181/0.303/0.237.
Conclusion: relaxing detection/min-eig/err gates does NOT help the 3cc7 twins (0.27 at g100 is already the best; others 0.28-0.35, within the ~0.04 noise of 31 flights); gains appear only on 500bc/bffc twins (d50+eig0.5: 500bc 0.146, bffc 0.290) and are not consistent on val90 rooms. 3cc7 twins locally are 0.27-0.34 m (seed 9302335 0.15-0.21), nowhere near server 0.607, so the local twins do not reproduce the 3cc7 failure; its cause is not identified by this audit. Recommend keeping DETECT_MIN_SCORE=100 and, if one more probe is wanted, d50+KLT_MIN_EIG=0.5 (needs val749 3-rep before use).
