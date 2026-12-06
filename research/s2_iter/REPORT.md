# S2 Slot-3 hybrid report (val749 3 reps; weighted = 12/6/6 class weights w/ hover share, computed by s2_iter/s2lib.swm; B149 recomputed 0.4070 vs 0.4040 in S1 report)
Source tav_s2.c = tav_s1.c + F1_SF gate (weak>=100 corners dropped while EMA strong share > S; strong = DETECT 430.7). Null tests: S=-1 == B149 and S=1.01 == B149+DETECT100, bit-identical ATEs (62-flight subset). Server fuel factor 0.86.
| build | R | W | F | weighted | peak local | srv-est | twin gain | twin cal |
|---|---|---|---|---|---|---|---|---|
| g38d100 | .277 | .457 | .634 | .4128 | 5.78 | 4.97 | 2.383 | .332 |
| B149 | .301 | .416 | .597 | .4070 | 6.16 | 5.29 | 2.605 | .312 |
| B149+d100 (b149d100) | .285 | .424 | .602 | .4017 | 6.11 | 5.25 | 2.569 | .315 |
| sf75 | .283 | .422 | .595 | .3978 | 6.18 | 5.31 | 2.482 | .321 |
| sf80 | .282 | .415 | .593 | .3956 | 5.96 | 5.12 | 2.455 | .324 |
| sf85 | .282 | .423 | .602 | .4003 | 6.11 | 5.25 | 2.515 | .319 |
| B149 GOV_B 4.3e6 (b149g43) | .300 | .418 | .610 | .4103 | 5.80 | 4.99 | 2.545 | .317 |
Ablation/TPE tasks (1,2,3) not run: Slot 3 took priority.
