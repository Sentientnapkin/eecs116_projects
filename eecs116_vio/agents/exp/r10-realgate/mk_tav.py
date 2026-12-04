"""mk_tav.py IN.c OUT.c : snace_vsc_fc2.c (HF SentientNapkin/gslv-stage3) -> reconstructed tav.c with the P1A_CAL governor
row cost (cost(r) = 33700 r + 450 r^2 instead of 105000 r), the only difference found in the f64/i32 constants and code of
the uploaded fc2_ta0_g38d100.wasm (wasm2wat diff). TA_MODE=0 / P1A_ROWCAP off are no-ops."""
import sys
s = open(sys.argv[1]).read()
old_cap = "static int gov_rows_cap(void) { double left = GOV_B - gov_used - GC_BATCH; return left > 0 ? (int)(left / GC_ROW) : 0; }"
new_cap = """#ifndef P1A_CAL
#define P1A_CAL 0
#endif
#if P1A_CAL /* calibrated row cost: 33700 r + 450 r^2 */
static inline double gov_row_cost(int r) { return 33700.0 * r + 450.0 * r * r; }
static int gov_rows_cap(void) { double left = GOV_B - gov_used - GC_BATCH; if (!(left > 0)) return 0; int r = 0; while (r < 100000 && gov_row_cost(r + 1) <= left) r++; return r; }
#else
static inline double gov_row_cost(int r) { return r * GC_ROW; }
static int gov_rows_cap(void) { double left = GOV_B - gov_used - GC_BATCH; return left > 0 ? (int)(left / GC_ROW) : 0; }
#endif"""
assert s.count(old_cap) == 1
s = s.replace(old_cap, new_cap)
old_u = "gov_used += GC_BATCH + rw * GC_ROW;"
assert s.count(old_u) == 2, s.count(old_u)
s = s.replace(old_u, "gov_used += GC_BATCH + gov_row_cost(rw);")
open(sys.argv[2], "w").write(s)
