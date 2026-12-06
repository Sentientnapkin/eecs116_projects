# green_gov (2026-12-01) - all CPU, val90 pool (final_accum/pools/val90), no test split
Sources: src/base.c = final_accum/best/snace_vsc_fc2.c + default-off GREEN switch (sn_gray green-only). Default build sha 2f842fb71f79f975 == final_accum g5 (checked).
src/ig.c = base.c + IG=1 per-frame governor log to stderr (bit-exact ATE). src/fx.c = base.c + PRIO / RBONUS switches (default off, sha unchanged).
Build: python3 mk2.py NAME "<F2 flags> GOV_B=5e6 [switch]" src/X.c ; eval: ./ev.sh NAME val90 (gen3/evals/gg_NAME__val90.json)
F2 = -mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1
Part 1: p1.sh (GREEN=1, PIXEL_STD 0.6/0.606/0.594 via sed on line 25). Part 2: iA5/iAU/iO5/iOU (IG=1; U = GOV_B=1e9 GOV_UMAX=1000; O = LV_PERIOD=0), an.py. Fixes: p3.sh.
Scoring: python3 ../wscore.py gg_NAME_r0+gg_NAME_r1+gg_NAME_r2 ; ../final_accum/score_live.py gain(peak*0.95e6, ATE*0.391/0.5334).
