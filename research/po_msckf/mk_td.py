"""mk_td.py SRC OUT : insert TD_DUMP (per-frame bg, update deltas to rotation/bg, by category) into tav.c. TD_DUMP=0 -> unchanged."""
import sys
s=open(sys.argv[1]).read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep('static int update(const double *r, const double *H, int k, double noise, double gate) {\n#if UPD_LR',
r'''#ifndef TD_DUMP
#define TD_DUMP 0
#endif
#if TD_DUMP
static int td_cat; static double td_dth[3][3], td_dbg[3][3]; static int td_n[3];
#define update update_core
#define TD_CAT1(x) do { td_cat = 1; x; td_cat = 0; } while (0)
#else
#define TD_CAT1(x) x
#endif
static int update(const double *r, const double *H, int k, double noise, double gate) {
#if UPD_LR''')
rep('    inject(dx);\n    return 1;\n}\n',r'''    inject(dx);
    return 1;
}
#if TD_DUMP
#undef update
static int update(const double *r, const double *H, int k, double noise, double gate) {
    double Ro[9], bo[3]; memcpy(Ro, R, sizeof Ro); memcpy(bo, bg, sizeof bo);
    int ok = update_core(r, H, k, noise, gate);
    if (ok) {
        double M[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) M[3*i+j] = R[3*i]*Ro[3*j] + R[3*i+1]*Ro[3*j+1] + R[3*i+2]*Ro[3*j+2];
        double w[3] = {0.5*(M[7]-M[5]), 0.5*(M[2]-M[6]), 0.5*(M[3]-M[1])};
        for (int i = 0; i < 3; i++) { double o = R0[i]*w[0] + R0[3+i]*w[1] + R0[6+i]*w[2]; td_dth[td_cat][i] += o; td_dbg[td_cat][i] += bg[i] - bo[i]; }
        td_n[td_cat]++;
    }
    return ok;
}
#endif
''')
assert s.count('msckf_update(batch, nb);')==8
s=s.replace('msckf_update(batch, nb);','TD_CAT1(msckf_update(batch, nb));')
rep('    write_state(out);\n#if HARDEN\n    hz_out_guard(out);\n#endif\n    if (GATE_DEBUG == 2)',r'''#if TD_DUMP
    { fprintf(stderr, "Y %d %.7g %.7g %.7g %.6g %.6g %.6g %.6g", frame_no, bg[0], bg[1], bg[2], sqrt(Pm[(BG+2)*MAXD+BG+2]), sqrt(Pm[0]), sqrt(Pm[MAXD+1]), sqrt(Pm[2*MAXD+2]));
      for (int cc = 0; cc < 2; cc++) { int c = 1 - cc; fprintf(stderr, " %d", td_n[c]); for (int i = 0; i < 3; i++) fprintf(stderr, " %.6g", td_dth[c][i]); for (int i = 0; i < 3; i++) fprintf(stderr, " %.6g", td_dbg[c][i]); }
      fprintf(stderr, "\n"); memset(td_dth, 0, sizeof td_dth); memset(td_dbg, 0, sizeof td_dbg); memset(td_n, 0, sizeof td_n); }
#endif
    write_state(out);
#if HARDEN
    hz_out_guard(out);
#endif
    if (GATE_DEBUG == 2)''')
open(sys.argv[2],'w').write(s)
