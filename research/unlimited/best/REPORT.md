# unlimited: accuracy regardless of fuel (val90 = 82 flights, 8 workers; tag un_*)
Base research/final_accum/best/snace_vsc_fc2.c (= r12/f3s.c). Reproduce (all in unlimited/):
  base_sn0.c = base.c with `#define SN 1` -> 0 (big-net path)
  python tools/mkgslv2.py gen3/agents/netv2/runs/X80 nets/X80.c --base base_sn0.c   (X80 = 32,48,64,96 net, direct 0.288 m/s; swaps the LV_NET=1 weight block)
  ./v.sh y4 nets/X80.c "NS_GEN=1 LV_PERIOD=30 TC_GAP=5" 0.7    (sed LV_PSCALE 1.35->0.7; flags GOV_B=1e9 GOV_UMAX=1000 + F2 flags + VVP_DEFER=1/2=1; mk2.py recipe)
  reps: PIXEL_STD 0.606 / 0.594 (y4b, y4c). eval: ./ev.sh NAME val90 (gen3/evalpool.py); tables ./sc.sh, research/wscore.py.
No training; no test data used. viobench check: not run. Weighted = .5R+.25W+.25F.
| build | val90 plain | weighted | peak M | gain(score_live) |
|---|---|---|---|---|
| fc2 reference (GOV_B 3.6e6, small net) | 0.5347 | - | 2.93 | 1.88 |
| g9 (GOV_B 9e6, prior best) | 0.4749 | - | 7.31 | 2.10 |
| u1 small net, GOV_B 1e9 sync, period 10 | 0.4766 | 0.4192 | 10.94 | 1.99 |
| big A160ft / final_9682 / X80 (period 10, PS 1.35) | 0.4808 / 0.4675 / 0.4616 | -/0.4054/0.4026 | 12-18.4 | 1.93-1.97 |
| X80 period 6 (x1, PS1.35) / period 6 PS 3 / 4.5 | 0.498 / 0.508 / 0.482 | | 19 | <1.8 |
| X80 PS 1.0 / 2.0 / 3.0 (period 10) | 0.481 / 0.456 / 0.457 | | 18 | |
| X80 period 15 PS1.35 / 20 PS1.0 (x13) | 0.459 / 0.451 | | 17.4 | 2.05 |
| X80 period 20 PS2 / 40 PS1 / 60 PS1 | 0.467 / 0.469 / 0.477 | | 17.5 | |
| X80 period 30 PS1.0 (y1) / PS0.7 (y4) | 0.454 / 0.449 | 0.396 / - | 17.7 | 2.06 |
| x13 3 reps | 0.4600 | 0.4064 | 17.83 | |
| **y4 3 reps (best)** | **0.4525** | **0.4007** | 17.81 | 2.03 |
| X80 + clones12/obs12 ; grid 14x9 | 0.4755 ; 0.5043 | | 27 ; 24 | worse |
Findings: (1) synchronous zero-latency net gives only ~0.475 (small net) -> 0.46 (X80); better nets help ~3%. (2) Higher re-anchor rate HURTS (period 6: 0.49-0.51), lower rate (period 20-30, smaller PS) is best: errors are correlated, so extra anchors are double counted. (3) More clones/obs/finer grid worse, as in round 3. Plateau ~0.45 (+-0.01 noise). Peak 17.8M is the sync X80 net frame (not the cap; 2e10 limit untouched).
Not done: net ensemble (weight swap), IMU-only ResMLP, training a wide net on the 9.7k flights (likely biggest remaining lever), val749 (not ready).
v3val (258, 1 run): x13 0.4623 / weighted 0.4475; y4 0.4673 / 0.4532 (fc2 ref 0.5203, g9 0.4661). So y4 ~ g9 on v3val; no robust gain over g9.
