"""r6.c -> r6x.c: r6-ate candidate switches. With every R6_* switch at its default the program is the same as r6.c.
    python3 patch_r6x.py r6.c r6x.c
"""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, n=1):
    global src
    assert src.count(old) == n, (old, src.count(old))
    src = src.replace(old, new)
# (a) overridable MSCKF constants
for name, val in [("MIN_OBS", "3              /* clone observations a feature needs */"), ("MIN_DEPTH", "0.2          /* m, triangulated depth accepted */"),
                  ("CHI2_Z", "1.645           /* per-feature gate: 95 % (Wilson-Hilferty approximation of the chi^2 quantile) */")]:
    rep(f"#define {name} {val}\n", f"#ifndef {name}\n#define {name} {val}\n#endif\n")
# (b) periodic re-anchor (fire 6) sigma: x R6_LVDEEP while the depth EMA > R6_DTH m, body-z axis x R6_LVZ
rep("static float tc_lcscale = 1.0f, tc_lcfloor = -1.0f;",
    "static float tc_lcscale = 1.0f, tc_lcfloor = -1.0f;\nstatic int r6_f6; /* r6-ate: the pending net measurement is a periodic re-anchor (fire 6) */\n"
    "#ifndef R6_LV\n#define R6_LV 0\n#endif\n#ifndef R6_LVDEEP\n#define R6_LVDEEP 1.0\n#endif\n#ifndef R6_DTH\n#define R6_DTH AN_DTH\n#endif\n"
    "#ifndef R6_LVZ\n#define R6_LVZ 1.0\n#endif\n#ifndef R6_LVXY\n#define R6_LVXY 1.0\n#endif\n")
rep("        sd[i] = s < fl ? fl : s; mu[i] = lc_out[6 + i];\n",
    "#if R6_LV\n        if (r6_f6) { s *= (exp(an_ld) > R6_DTH ? R6_LVDEEP : 1.0) * (i == 2 ? R6_LVZ : R6_LVXY); }\n#endif\n"
    "        sd[i] = s < fl ? fl : s; mu[i] = lc_out[6 + i];\n")
rep("        tc_lcscale = (float)(tc_fire == 6 ? LV_PSCALE : TC_RE_SCALE); tc_lcfloor = (float)TC_RE_FLOOR;\n",
    "        tc_lcscale = (float)(tc_fire == 6 ? LV_PSCALE : TC_RE_SCALE); tc_lcfloor = (float)TC_RE_FLOOR; r6_f6 = tc_fire == 6;\n")
open(sys.argv[2], "w", newline="\n").write(src)
print("ok")
# (c) R6_DBG: one stderr line per step with the governor counters (diagnosis builds only)
src = open(sys.argv[2]).read()
old = "#if defined(PROF) && GOV\n    PV(43,"
assert src.count(old) == 1
src = src.replace(old, "#if R6_DBG\n    { static int r6_step; fprintf(stderr, \"R6 %d %.0f %d %d %d %d %d %d %d %d %d\\n\", ++r6_step, gov_used / 1000, gov_klt_cnt, tc_rows, gov_nb, gov_ncell, gov_units, gov_mapdid, lc_active && !lc_applied, nclones, frames_since_clone); }\n#endif\n" + old)
open(sys.argv[2], "w", newline="\n").write(src)
print("ok dbg")
# (d) R6_GBR: separate model budget for the MSCKF rows (gov_rows_cap); detection / map / net micro-steps keep GOV_B
src = open(sys.argv[2]).read()
old = "static int gov_rows_cap(void) { double left = GOV_B - gov_used - GC_BATCH;"
assert src.count(old) == 1
src = src.replace(old, "#ifndef R6_GBR\n#define R6_GBR GOV_B\n#endif\nstatic int gov_rows_cap(void) { double left = R6_GBR - gov_used - GC_BATCH;")
open(sys.argv[2], "w", newline="\n").write(src)
print("ok gbr")
