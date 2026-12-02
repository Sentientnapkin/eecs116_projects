P3 persistent-landmark oracle (diagnostic only; no wasm candidate). Base fc2_trackage_g7 (base_g7.c = p0b_forest_oracle/base_g7.c).
1. python3 mk_p3.py base_g7.c src_or.c ; P3TAB=<stage1/data/or_tab.bin> python3 mk_p3.py base_g7.c src_or_v90.c   (or_block4.c = P0B harness + OR_SLAM landmark block)
2. bash queue.sh, queue2.sh, queue3.sh (forest pool, invalid for val90: wrong GT table, in old_invalid/), then queue4.sh (valid val90, 3 reps via OR_SEED). python3 summ.py.
OR_SLAM=1: landmark = GT triangulation + N(0,NS) ; OR_SLAM=2: filter's own triangulation frozen at creation (inflated sigma SL+SLR*depth). Measurements = GT projection + 0.5 px (perfect re-detection), fixed-point EKF bearing update on TH/P.
