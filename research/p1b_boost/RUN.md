p1b_boost: base = research/r2_trackage/builds/ta_g7_m3_r{0,1,2}/src/solution.c (copied to src/base_r*.c)
patch: python3 patch.py src/base_rK.c src/p_rK.c   (default-off BST_* switches; defaults build sha 092c404d = base)
build: python3 mk.py NAME "$(cat flags_base.txt) BST_FLOOR=25 BST_L3=1 BST_ITERS=3" src/p_rK.c
eval: ./ev.sh NAME val90 ; PL=gen3/pools ./ev.sh NAME val749 ; screen = run1.sh/run2.sh, stats+val749 = run3.sh, rates: python3 rates.py NAME val90
score: python3 ../wscore.py fa_NAME_r0+fa_NAME_r1+fa_NAME_r2
