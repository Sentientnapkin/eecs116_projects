# final_accum report (val90 = 82 flights; v3val pool = 258 flights; all numbers measured locally, 8 workers)

Pipeline: `mk.py`/`mk2.py` (wasi-sdk Linux build), `ev.sh` (gen3/evalpool.py), `sumry.py`, scripts `run_all1..5.sh`. Raw: `summary_val90.txt`, `a2_ablation.tsv`.
Source patches: r2-fuelexact tools in `r12/tools` (patch_upd -> s1.c; patch_gate -> s2.c; patch_s -> r2.c), VVP deferral edit -> `r12/s1e.c`.

## 1. Reproduction
Linux build of snace_vsc solution.c (no flags): sha 162b84be... (not 3f6ba021..., Windows vs Linux toolchain). Val90: mean 0.5334 / median 0.4524 (fo 0.700, ro 0.280, wa 0.552), peak fuel 4.033 M. Matches 0.5334. (Server saw 3.83 M peak; local val90 max is 4.03 M.)

## 2. A2 attribution (val90; weight w means LV_PSCALE = 1.35/sqrt(w); off = LV_PERIOD=0)
| arm | all mean/med/p90 | room mean/med/p90 | forest | warehouse |
|---|---|---|---|---|
| off | 0.567/0.489/0.988 | 0.342/0.304/0.536 | 0.746/0.725/1.099 | 0.553/0.489/0.924 |
| 0.25x (PSCALE 2.7) | 0.523/0.450/0.994 | 0.312/0.258/0.563 | 0.706/0.680/1.132 | 0.494/0.464/0.803 |
| 0.5x (1.909) | 0.552/0.439/1.099 | 0.335/0.234/0.585 | 0.731/0.703/1.144 | 0.532/0.444/0.939 |
| 1.0x stock (1.35) | 0.533/0.452/0.933 | 0.280/0.268/0.427 | 0.700/0.629/1.103 | 0.552/0.466/0.965 |
Read: A2 off costs +6% mean (0.567 vs 0.533), mostly room and forest; non-monotonic in weight (0.25x best on mean, 0.5x worst), so the arm differences below ~0.03 m are within run-to-run noise (PIXEL_STD +-1% reps differ by 0.015 m on the mean). Honest conclusion: A2 is worth ~0.03 m; the weight is flat. Bias/integrated displacement diagnostics: not run (per coordinator, spectrum part left to forensics agent).

## 3. Fuel
- r2-fuelexact full patch (upd+gate+s) is NOT bit exact on snace_vsc: all 82 flights differ (mean 0.5406). Cause: patch_gate (checked by bisection p1/p2) ignores SC_GATE's per-feature sigma. patch_upd alone (p1) IS bit exact (82/82 identical ATE): peak 4.033 -> 3.719 M, mean fuel 2.27 -> 1.72 M. patch_s is neutral. I did not repair patch_gate.
- With p1 the peak is frame 0 (VVP vanishing-point RANSAC adds ~1.2 M on top of the first detect). VVP_DEFER=N runs VVP N vision frames later (not bit exact: tilt applied with frame-N image): defer 1 -> peak 3.289 (0.5382); defer 3 -> peak 3.105 M, mean 0.5334 (build e3, the candidate). Remaining peak is the governor regime (~3.0 M).
- GOV_B sweep on the cut build (modelled-fuel budget; the cuts make actual fuel < modelled, so lowering GOV_B only starves the filter and does not move the peak 3.105 M, which is set by the non-governed frames):
| build | mean ATE | median | peak | mean fuel |
|---|---|---|---|---|
| ref (snace_vsc) | 0.5334 | 0.4524 | 4.033 | 2.27 |
| p1 (upd cut only, bit-exact) | 0.5334 | 0.4524 | 3.719 | 1.72 |
| e3 (p1 + VVP defer 3) | 0.5334 | 0.4351 | 3.105 | 1.72 |
| e3 GOV_B 3.2e6 | 0.5583 | 0.5005 | 3.105 | 1.61 |
| e3 GOV_B 2.9e6 | 0.6358 | 0.5719 | 3.105 | 1.51 |
| e3 GOV_B 2.7e6 | 0.6423 | 0.5230 | 3.105 | 1.45 |
| e3 GOV_B 2.4e6 | 0.8532 | 0.5776 | 3.105 | 1.34 |
(GOV_UMAX=25 has no effect.) Same story on r2 (full) with lower GOV_B. Lower GOV_B is strictly worse, drop it.

3 replicates (PIXEL_STD 0.6 / 0.606 / 0.594), val90 mean: ref 0.5334/0.5479/0.5495 = 0.5436 (peak max 4.033); e3 0.5334/0.5385/0.5520 = 0.5413 (peak max 3.105).
v3val (258 flights, single run): ref 0.5012 / peak 4.057; e3 0.5056 / peak 3.142 (+0.9% ATE; room 0.334 vs 0.296, wa 0.601 vs 0.623, fo 0.779 vs 0.732); e3 with GOV_B 3.2e6 0.5238.

Score delta = 1.15 ln(peak_old/peak_new) - 3.9 ln(ATE_new/ATE_old):
- e3 val90 (3-rep mean): +0.300 +0.017 = **+0.32**; v3val: +0.300(ish, 1.15 ln(4.057/3.142)=0.294) - 0.034 = **+0.26**.
- e3 GOV_B 3.2e6: peak same, ATE +4.7% val90 => about +0.12 net, worse than e3.

## 4. Candidate and recommendation
Best: `best/snace_vsc_fc.wasm`, sha256 a72aa73b282f307ca89ed2a5e741cd7010954ec9a4b5e070a21cc4c69c5815a5 (source `best/snace_vsc_fc.c`; Linux wasi-sdk build: `python3 mk2.py e3 "-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=3" r12/s1e.c`). Settings: all snace_vsc settings unchanged (GOV_B 3.6e6, LV_PSCALE 1.35, PIXEL_STD 0.6); patch_upd register-block fuel cuts; VVP deferred 3 frames. viobench check: not run (no viobench CLI invoked here).
Recommendation: submit-worthy only if the verifier confirms (a) viobench check passes, (b) peak ~3.1 M on the server (server peaks ran ~5% below local, expect ~2.95 M), (c) ATE not worse than ~+3%. Expected local gain about +0.26 to +0.32 score points; r5_klt (0.391 @ 2.80M) would still be lower on fuel. Further lever not done: fix patch_gate for SC_GATE (gives r2's extra ~-12%) and then a smaller GOV_B may become peak-effective.

# Round 2 (fixed gate patch, split VVP)
- r12/tools/patch_gate.py fixed (the r1_hph call now goes after the SC_GATE `sigma2 /= fc_hw*fc_hw` block). Full r2 patch with VVP_DEFER=0 (build f0) is bit exact on val90: 0 of 82 ATE differ from snace_vsc; mean fuel 2.27 -> 1.61 M, peak 4.033 -> 3.719 M (frame 0 VVP).
- f3 (VVP_DEFER=3 monolithic): peak 3.105 M, ATE 0.5334. Only 2 of 98,400 frames exceed 2.8 M; the peak is VVP (~1.1-2 M) landing on frame 3. Moving it to frame 4 or 7 was worse (3.26/3.18 M).
- Split VVP (r12/f3s.c: vvp_collect = edge scan at vision frame D1, vvp_finish = RANSAC + refine + update D2 frames later, `VVP_DEFER=D1 VVP_DEFER2=D2`): (1,1) peak 2.931 M ATE 0.5347; (2,2) 2.886 / 0.5458; (2,4) 2.886 / 0.5463; (1,3) 3.101 / 0.5449.
- Remaining peak (2.89 M, one flight frame 504, then 2.77 ...) is the governed steady state, not startup. GOV_B 3.5/3.4/3.3e6 on s11: ATE 0.580/0.542/0.578, peak unchanged: governor does not help. Not done: other startup frames (gray conversion/net prep) are not peaks any more (frames 0-12 mean <=2 M).
| build | val90 mean (reps 0.6/0.606/0.594) | peak | v3val (258) mean / peak |
|---|---|---|---|
| snace_vsc | 0.5334/0.5479/0.5495 = 0.5436 | 4.033 | 0.5012 / 4.057 |
| fc (e3, round 1) | 0.5334/0.5385/0.5520 = 0.5413 | 3.105 | 0.5056 / 3.142 |
| fc2 (s11) | 0.5347/0.5363/0.5306 = 0.5339 | 2.931 | 0.5203 / 2.886 |
Score delta vs snace_vsc: fc2 val90 +0.37 +0.07 = +0.43; v3val +0.39 -0.15 = +0.25 (single v3val run; v3val ATE +3.8% is within the ~+-3% run noise seen between replicates but is a warning). fc: +0.32 / +0.26.
Candidate: best/snace_vsc_fc2.wasm sha256 24fd10b2456f5b9bf77fca3977b2b4ebc013bd1fa73be353c54c083f44ac0118; build: python3 mk2.py s11 "-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000 VVP_DEFER=1 VVP_DEFER2=1" r12/f3s.c. viobench check not run.

# Round 3 (budget sweep on fc2; score = score_live.gain(peak*0.95, ATE*0.391/0.5334); val90 82 flights)
Build: python3 mk2.py gN "<F2 flags> VVP_DEFER=1 VVP_DEFER2=1 GOV_B=Ne6" r12/f3s.c ; eval ev.sh; table via sc.sh.
| build | ATE | peak M | score |
|---|---|---|---|
| fc2 (GOV_B 3.6) | 0.5347 | 2.93 | 1.88 |
| g4 | 0.5224 | 3.11 | 1.96 |
| g5 (reps .4988/.4972/.5234) | 0.4988 | 3.95 | 2.07 (reps 2.07/2.10/1.88) |
| g6 | 0.4937 | 5.24 | 2.04 |
| g7 | 0.5036 | 5.74 | 1.94 |
| g9 (reps .4749/.4838/.4904) | 0.4749 | 7.31 | 2.10 (2.10/2.05/2.00) |
| g12 | 0.4752 | 7.35 | 2.10 |
v3val(258): fc2 0.5203/2.89 -> 1.99; g5 0.4804/4.09 -> 2.21; g9 0.4661/7.31 -> 2.17.
Accuracy knobs (f3k.c, MAX_CLONES/MAX_OBS now -D overridable): clones12/obs12 @5e6 0.517 (1.86), @9e6 0.515 (1.70); clones10/10 0.526; grid 14x9 0.576/0.525; clones12/obs10 0.586. All worse than plain g5/g9: no accuracy purchasable beyond GOV_B.
Not found: r5_klt source (no KLT_CACHE anywhere in repo/git). Front end is already SIMD (F_PYR gray+pyramid exact, KLT_INT=1 integer SIMD KLT) in the base, so no int8/i16 port left there. f64->f32 and A2 int8 net: not run (fuel is per instruction; no retrained int8 net available).
Best: best/snace_vsc_fc2_g5.wasm (GOV_B 5e6). viobench check: not run.
