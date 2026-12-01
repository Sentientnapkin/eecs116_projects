# d2_riekf (zero training; no leak_check needed). Fuel limit removed (GOV_B=1e9) per coordinator.
Patch: python3 mkri.py SRC DST adds default-off RIEKF switch (RIEKF=0 bit-exact: y0 sha == unlimited_y4 sha 0bb02b4d).
A2 off: python3 ../paradigm_diag/stage1b/mkdiag.py base.c base_diag.c; python3 mkri.py base_diag.c ri_diag.c (+ST print in std coords);
  python3 mk.py r0|r1 "LV_PERIOD=0 DIAG=1 GOV_B=1e9 RIEKF=0|1" ri_diag.c; ./ev.sh r0|r1 val90; kf.py r0|r1 val90 -> kfv_*.txt; wscore d2_r0 d2_r1
A2 on: python3 mkri.py ../unlimited/best/unlimited_y4.c y4ri.c (y4ri_b/_c: PIXEL_STD/FC_RMAX 0.606/0.594); mk.py y0|y1|y1b|y1c with y4 flags (+RIEKF=0|1); ./runB.sh
