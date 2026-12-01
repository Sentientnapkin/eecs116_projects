# VERIFY fc vs fc2 (independent re-measure)
Artifact: snace_vsc_fc2.wasm sha256 24fd10b2456f5b9bf77fca3977b2b4ebc013bd1fa73be353c54c083f44ac0118. viobench check ok (5 steps), 0 imports, exports abi_version/alloc/frame_width/init/step. Rebuild (mk2.py, flags in REPORT.md, best/snace_vsc_fc2.c) reproduces sha exactly (builds/vfy2). Source == r12/f3s.c.
Diff vs fc.c: only insertions in update kernels (+290 and +710 lines, r2 fuel cuts) and a few edits in VVP (vvp_collect/vvp_finish split, VVP_DEFER2). No training, no leakage surface.
Replicates: PIXEL_STD 0.6/0.606/0.594 rebuilds of ref(snace_vsc), fc, fc2; val90 (82 flights) and v3val (258); paired per flight on 3-rep mean; bootstrap 95% CI, 5000 resamples. Scripts: scratchpad an.py, sumry.py.
| pool | ref | fc | fc2 | fc-ref (CI) | fc2-ref (CI) | fc2-fc (CI) |
|---|---|---|---|---|---|---|
| val90 | 0.5436 | 0.5413 | 0.5339 | -0.002 [-0.027,+0.024] | -0.010 [-0.037,+0.017] | -0.007 [-0.030,+0.013] |
| v3val | 0.5025 | 0.5061 | 0.5136 | +0.004 [-0.011,+0.018] | +0.011 [-0.002,+0.025] | +0.008 [-0.004,+0.020] |
Pooled (340 flights): ref 0.5124, fc 0.5146 (+0.4%), fc2 0.5185 (+1.2%). All CIs include 0: ATE is indistinguishable.
Max peak (M, local): ref 4.03/4.01/3.99 val90, 4.06/4.19/4.44 v3val; fc 3.105 and 3.142 in every rep; fc2 2.931 val90 every rep, v3val 2.886/3.134/2.899 (one rep hit 3.134, so fc2's peak edge is not robust: worst case ~= fc).
Score delta vs snace_vsc (server 0.391 @ 3.83M; server peak ~5% below local):
- fc: peak ~2.98M, ATE +0.4% -> +0.28 -0.02 = about +0.27
- fc2: typical peak ~2.8-2.9M (+0.33..0.34), ATE +1.2% -> -0.05 = about +0.29 typical; worst case (3.13 local, 2.98 server) about +0.23
Expected server: fc ~0.393-0.40 m @ ~2.98M; fc2 ~0.395-0.40 m @ 2.8-2.98M.
Verdict: toss-up (fc2 +0.02 expected, within noise, higher variance). Recommend submitting fc (a72aa73b...), already verified; fc2 is the choice only if maximising expectation.
