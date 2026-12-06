# P2D (clone marginalisation) - NEGATIVE
base: ../r2_trackage/builds/ta_g7_m3_r0/src/solution.c (copied to base.c, flags in base_flags.txt)
python3 patch.py            # base.c -> p2d.c (switches P2D, P2D_DISP, P2D_NT, P2D_MINC; default off, ctl_r0 sha 092c404d == base)
./mk.sh ctl "" ; ./mk.sh a1 "P2D=1"; ./mk.sh a2 "P2D=2"; ./mk.sh a3 "P2D=1 P2D_MINC=8"; ./mk.sh a4 "P2D=2 P2D_MINC=8 P2D_DISP=2.0"
./run1.sh ; ./run2.sh       # val90 x3 reps (PIXEL_STD .6/.606/.594), evals gen3/evals/fa_p2d_*
python3 ../wscore.py fa_p2d_a1_r0+fa_p2d_a1_r1+fa_p2d_a1_r2 ...
