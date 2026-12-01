VERDICT: SUBMIT (independent re-measure)
- sha256 a72aa73b...c5815a5 matches; `viobench check` ok (5 steps); 0 imports; exports abi_version/alloc/frame_width/init/step.
- Rebuild (mk2.py e3 flags, r12/s1e.c, == best/snace_vsc_fc.c) reproduces sha exactly.
- Source = builds/ref snace_vsc + R1/R2 update-kernel fuel cuts + VVP_DEFER=3 (910-line diff, all in kernels/VVP).
- Leakage: no training (classical filter); evaluated on val pools only.
- twin120: only 8/120 flights score in this checkout (unusable); used val90 and v3val, paired vs ref.
- val90 (82): ATE 0.5334 vs 0.5334, median 0.435 vs 0.452, peak 3.105M vs 4.033M; 43 identical, 9 worse >0.1m, 11 better >0.1m.
- v3val (258): ATE 0.5056 vs 0.5012 (+0.9%), peak 3.142M vs 4.057M; 32 worse / 33 better >0.1m; no errors.
- Expected server: ATE ~0.39-0.40, peak ~2.95M (server ~5% below local). Est. gain ~ +0.27 (peak term +0.30, ATE term -0.03).
Risks: VVP deferral is not bit-exact (per-flight swings up to 0.67 m both ways); median peak 2.68M so peak is a startup/governor frame.
