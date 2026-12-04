"""patch_dbg.py IN.c OUT.c : add R7_DBG (default 0): per-stage world velocity / accel bias / tilt dump for the first R7_DBGN frames."""
import sys
s = open(sys.argv[1]).read()
hdr = '''#ifndef R7_DBG
#define R7_DBG 0
#endif
#ifndef R7_DBGN
#define R7_DBGN 80
#endif
'''
s = hdr + s
fn = '''#if R7_DBG
static int r7_f;
static void r7_dump(const char *st) {
    if (r7_f > R7_DBGN) return;
    double v[3]; m3tvec(R0, vel, v);
    fprintf(stderr, "R7 %d %s %.3f %.3f %.3f | ba %.3f %.3f %.3f | sv %.3f %.3f %.3f | lc %d %d mv %d nan %d\\n", r7_f, st, v[0], v[1], v[2], ba[0], ba[1], ba[2],
            sqrt(Pm[V * MAXD + V]), sqrt(Pm[(V + 1) * MAXD + V + 1]), sqrt(Pm[(V + 2) * MAXD + V + 2]), lc_active, lc_applied, moving, tc_nanch);
}
#define R7D(x) r7_dump(x)
#else
#define R7D(x) ((void)0)
#endif
int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {'''
a = 'int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {'
assert s.count(a) == 1; s = s.replace(a, fn)
def rep(old, new):
    global s
    assert s.count(old) == 1, old; s = s.replace(old, new)
rep("    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();\n",
    "#if R7_DBG\n    r7_f++;\n#endif\n    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();\n    R7D(\"prop\");\n")
rep("    if (imu_count) imu_measurements(imu, imu_count);\n#if TC_RAD", "    if (imu_count) imu_measurements(imu, imu_count);\n    R7D(\"imu\");\n#if TC_RAD")
rep("    tc_rows = 0;\n    vision(frame);\n", "    R7D(\"lc\");\n    tc_rows = 0;\n    vision(frame);\n    R7D(\"vis\");\n")
open(sys.argv[2], "w").write(s)
