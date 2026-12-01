"""mkdiag.py SRC DST : copy SRC (snace_vsc.c family) to DST adding behaviour-neutral diagnostics (stderr only) under #if DIAG:
  ST lines (filter state + 15x15 core covariance every DIAG_EVERY frames), NIS lines (accepted-or-not msckf batch updates),
  CL (clone id -> frame time), OB (observations of features entering a msckf batch, for KLT-residual statistics)."""
import sys,re
src=open(sys.argv[1]).read()
def rep(old,new,cnt=1):
    global src
    assert src.count(old)==cnt,(old[:60],src.count(old))
    src=src.replace(old,new)
# 1. declarations before update()
rep("static int update(const double *r, const double *H, int k, double noise, double gate) {\n#if UPD_LR",
"""#ifndef DIAG
#define DIAG 0
#endif
#ifndef DIAG_EVERY
#define DIAG_EVERY 4
#endif
static int diag_tag;
static int update(const double *r, const double *H, int k, double noise, double gate) {
#if UPD_LR""")
# 2. NIS print right after m2 computed in the main update()
rep("""    chol_solve(Sm, k, y); /* y = S^-1 r */
    double m2 = 0;
    for (int a = 0; a < k; a++) m2 += r[a] * y[a];
    if (m2 > gate) { ST(st_ugate++); return 0; }""",
"""    chol_solve(Sm, k, y); /* y = S^-1 r */
    double m2 = 0;
    for (int a = 0; a < k; a++) m2 += r[a] * y[a];
#if DIAG
    if (diag_tag) fprintf(stderr, "NIS %d %d %.5g %.5g\\n", diag_tag, k, m2, noise);
#endif
    if (m2 > gate) { ST(st_ugate++); return 0; }""")
# 3. tag the plain msckf_update
rep("""    int k = build_rows(batch, nbatch);
    if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);""",
"""    int k = build_rows(batch, nbatch);
#if DIAG >= 2
    for (int b = 0; b < nbatch; b++) { const Obs *o = &batch[b]; fprintf(stderr, "OB %d %d %d", frame_no, o->edge, o->n); for (int j = 0; j < o->n; j++) fprintf(stderr, " %d %.6f %.6f", o->cid[j], o->x[j], o->y[j]); fprintf(stderr, "\\n"); }
#endif
    diag_tag = 1;
    if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);
    diag_tag = 0;""")
# 4. clone id -> time
rep("    clones[nclones].id = clone_counter++;\n",
"""#if DIAG >= 2
    fprintf(stderr, "CL %d %.5f\\n", clone_counter, last_t);
#endif
    clones[nclones].id = clone_counter++;
""")
# 5. state dump before the final write_state in step()
rep("""#if HARDEN
    hz_watch();
#endif
    write_state(out);""",
"""#if HARDEN
    hz_watch();
#endif
#if DIAG
    if (frame_no % DIAG_EVERY == 0) {
        fprintf(stderr, "ST %d %.5f", frame_no, t);
        for (int i = 0; i < 9; i++) fprintf(stderr, " %.9g", R0[i]);
        for (int i = 0; i < 9; i++) fprintf(stderr, " %.9g", R[i]);
        for (int i = 0; i < 3; i++) fprintf(stderr, " %.9g", pos[i]);
        for (int i = 0; i < 3; i++) fprintf(stderr, " %.9g", vel[i]);
        for (int i = 0; i < 3; i++) fprintf(stderr, " %.9g", bg[i]);
        for (int i = 0; i < 3; i++) fprintf(stderr, " %.9g", ba[i]);
        for (int i = 0; i < 15; i++) for (int j = i; j < 15; j++) fprintf(stderr, " %.6g", Pm[i * MAXD + j]);
        fprintf(stderr, "\\n");
    }
#endif
    write_state(out);""")
rep("    for (int i = 0; i < 3; i++) omega[i] = imu[7 * (count - 1) + 4 + i];\n",
"""#if DIAG
    fprintf(stderr, "INIT fx %.9f ax %.9f t %.5f count %d t0row %.5f\\n", fx, imu[1], t, count, imu[0]);
#endif
    for (int i = 0; i < 3; i++) omega[i] = imu[7 * (count - 1) + 4 + i];
""")
open(sys.argv[2],'w').write(src)
