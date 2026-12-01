# r2_trackage (track-age sigma)
fit: python fit.py (d1_pixunc data/tp96, data/val90) -> fit.out; train fit s0^2=0.0367 q=0.0175 (median-based, k>=1)
src: ta.c = snace_vsc_fc2.c + TA_MODE patch in feature_rows (default off) + MAX_CLONES/OBS #ifndef; r6ta.c same patch on snace_vsc solution.c GOV_B 7e6; base.c = fc2 with the #ifndef; r6ref.c = solution.c GOV_B 7e6
run: run1.sh (screen), run2.sh (g5/g7 3 reps; its c12o12 rows were invalid: -D ignored), run3.sh (c6o8/c12o12 valid), run4.sh (r6ref/r6ta); mk2.py, ev.sh here
table: python3 ../wscore.py fa_NAME_r0+fa_NAME_r1+fa_NAME_r2
