# startup_room: does the early (0-10 s) error set Room's level?  Verdict: no, and no zero-fuel startup switch helps.

Base: snace_vsc (`final_accum/snace_vsc.c` == `Final Project/classical_vio/snace_vsc/solution.c`). val90 (82 flights: 22 room / 30 forest / 30 warehouse). CPU only, no training, nothing from raw/test or twin sets.

## 1. Attribution (diag.py, traj.py, attr.py; data = instrumented v3 runs in forensics/d3v3, estimate.tum + twist.txt vs GT)
Means per env x start type (hover = start speed ~0.05 m/s, mid = mid-flight start, ~1 m/s):

| env/start | n | ATE | share of sq. err in first 3 s | ATE t>3 s raw / after removing e(3 s) | max pos err in 0-3 s | start speed |
|---|---|---|---|---|---|---|
| room hover | 6 | 0.328 | 0.5% | 0.336 / 0.323 | 0.12 | 0.04 |
| room mid | 16 | 0.262 | 8.4% | 0.258 / 0.253 | 0.60 | 0.96 |
| forest hover | 12 | 0.602 | 0.4% | 0.617 / 0.674 | 0.22 | |
| forest mid | 18 | 0.765 | 2.2% | 0.778 / 0.835 | 0.77 | 1.07 |
| warehouse hover | 19 | 0.487 | 0.8% | 0.498 / 0.546 | 0.29 | |
| warehouse mid | 11 | 0.666 | 1.8% | 0.679 / 0.727 | 0.44 | 1.55 |

Room, error vs time (mean, m): hover 0.03/0.06/0.05/0.12/0.24 at 0.5/1/3/5/10 s; mid-flight 0.16/0.34/0.18/0.18/0.17.
Velocity error (m/s) mean at 0.1/1/3/10 s: room mid 0.98/0.73/0.11/0.07; hover 0.05/0.07/0.08/0.10.

Findings:
- Hover starts (6 of 22 rooms, also 31/61 of the others) have essentially no early error (0.5% of squared error in first 3 s) yet Room hover ATE is 0.33. The ATE is not an early effect there; it accrues 3-10 s onward (0.05 m at 3 s -> 0.24 m at 10 s).
- Mid-flight starts: at t=0.1 s velocity error equals the start speed (filter starts at 0), the net lands at about 0.25 s and the error drops to 0.4, but in several flights velocity error then GROWS again between 0.5 and 1.5 s (e.g. 9300037: 1.1 -> 2.2 m/s, 9300176, 9300242, 9300191: 1-2 m/s) before the next re-anchors pull it back. Position error peaks at 0.3-1.0 m at 1-1.5 s in those flights and falls back to about 0.2 m by 3 s (loop closed by later re-anchors/vision). Tilt error at 3 s 0.5-1.2 deg and yaw 0.2-1.5 deg: too small to cause 1-2 m/s errors (1 deg = 0.17 m/s^2), so the 0.5-1.5 s velocity excursions come from the early inter-anchor period (IMU + vision with a tiny baseline), not tilt/bias.
- But those excursions do not set the level: e(3 s) carried forward explains almost none of the later error (removing it changes ATE(t>3) by 0.005 in room mid; worse in forest/warehouse). Room per-flight ATE correlates 0.15 with max early error and -0.15 with the first-3 s share.
- Conclusion: start-up (velocity before the first landing, tilt, yaw, bias convergence) is not what makes Room 0.28; consistent with the earlier oracle result (true initial velocity/gravity gave no gain). Bias state was not instrumented separately (DS_POST has no bias columns); the above rules it out indirectly via the oracle notes and the tilt numbers, not by direct measurement.

## 2. Zero-fuel switches (es.c = snace_vsc + default-off switches; `es_switches.patch`; es0 = defaults reproduces val90 0.533 exactly, sha256 prefix 162b84be82c33813)
Switches: ES_PIX_K/ES_PIX_T (pixel noise and reprojection gate multiplier ramped 1 at ES_PIX_T), ES_HOLD_T (no MSCKF updates before t), ES_RE_K/ES_RE_T (net periodic re-anchor sigma multiplier early), ES_EIG_K/ES_EIG_T (triangulation conditioning threshold = min-parallax proxy early).

val90, 1 run each (Delta vs es0 in brackets; paired SE of the all-flight mean difference is 0.014-0.04):

| build | all mean (med, p90) | room | forest | warehouse | peak fuel |
|---|---|---|---|---|---|
| es0 (= snace_vsc) | 0.533 (0.452, 0.93) | 0.280 | 0.700 | 0.552 | 4.03 M |
| pix x3 ramp 3 s | 0.530 (0.434, 0.98) | 0.286 (+.005) | 0.739 | 0.499 | 4.15 M |
| pix x2 ramp 2 s | 0.535 (0.456, 1.02) | 0.295 (+.015) | 0.703 | 0.544 | 3.99 M |
| hold MSCKF 1 s | 0.540 (0.457, 0.87) | 0.306 (+.025) | 0.722 | 0.530 | 4.31 M |
| hold MSCKF 2 s | 0.555 (0.475, 0.94) | 0.316 (+.036) | 0.719 | 0.565 | 4.06 M |
| re-anchor sigma x0.5, 3 s | 0.541 (0.466, 0.99) | 0.298 (+.017) | 0.729 | 0.530 | 4.09 M |
| re-anchor sigma x2, 3 s | 0.528 (0.465, 0.97) | 0.298 (+.018) | 0.705 | 0.520 | 4.20 M |
| conditioning x100, 3 s | 0.595 (0.476, 1.02) | 0.320 (+.040) | 0.716 | 0.675 | 4.10 M |

Room got worse (or equal within noise) under every switch. The all-flight gains (-0.004, -0.005) are inside noise (SE 0.014-0.029) and come from warehouse, not Room. Per-flight changes are chaotic (small perturbation changes late-flight trajectory), so differences below about 0.03 are not resolvable on 82 flights. Peak fuel of some variants is above 4.03 M (4.31 M for hold1), so none is free of fuel risk.

Accept rule (Room improves and nothing else regresses): nothing passes. No replicates (runs are deterministic; the effect sizes are inside the chaos noise and the sign for Room is uniformly non-positive) and no v3val second opinion were run, since there is nothing to confirm. Not tried: delayed vision until first net velocity (already done by snace_vsc: NS_HOLD=1), stronger/shorter START prior (the prior is replaced by the net at 0.25 s; irrelevant for hover which has no early error), per-feature min-baseline gating beyond the conditioning proxy.

## Reproduce
```
cd research/startup_room
cp ../final_accum/snace_vsc.c base.c ; patch via es_switches.patch -> es.c
MK=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
$MK mk.py es0 "" es.c ; $MK mk.py pix3t3 "ES_PIX_K=3.0 ES_PIX_T=3.0" es.c   # etc, see sweep1.sh
./ev.sh <name> val90      # -> logs/<name>.val90.log, gen3/evals/su_<name>__val90.json
$MK cmp.py es0 val90 es0 pix3t3 ...     # comparison table
/data/backups/rganapa/Sebastian/venv-viobench-9b1b079/bin/python -I diag.py|traj.py|attr.py   # attribution
```
Patch: none recommended (es.c is neutral at defaults; leave out of the submission).
