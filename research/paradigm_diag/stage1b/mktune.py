"""mktune.py SRC DST [features...] : SRC (snace_vsc.c family) -> DST with the first top-level #define of the tunables wrapped in #ifndef
(so -D overrides work) plus optional behaviour switches (all default OFF = bit-identical to SRC):
  huber  : OBS_HUBER (per-observation Huber, pre-nullspace row weights) and CAUCHY_C (feature-level Cauchy weight, hard gate replaced by CAUCHY_GATE x chi2 gate)
  fej    : FEJ=1 first-estimates Jacobians for point-feature clone Jacobians
  gtinit : GTINIT=1 per-flight (keyed by fx) velocity/bias init from stage1b/gtinit_table.h
"""
import sys, re
src = open(sys.argv[1]).read(); feats = sys.argv[3:]
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:70], src.count(old))
    src = src.replace(old, new)
for name in ['MAX_CLONES', 'MAX_OBS', 'PIXEL_STD', 'FC_RMAX', 'LV_PSCALE', 'GYRO_NOISE', 'ACCEL_NOISE', 'GYRO_BIAS_WALK', 'ACCEL_BIAS_WALK', 'ITER_UPD', 'GOV_B']:
    m = re.search(r'^#define %s\b(.*)$' % name, src, re.M)
    if m and not re.search(r'#ifndef %s\b' % name, src[:m.start()][-80:]):
        src = src[:m.start()] + '#ifndef %s\n#define %s%s\n#endif' % (name, name, m.group(1)) + src[m.end():]
if 'huber' in feats:
    # per-observation Huber weights on the rows of a feature before the nullspace projection; feature-level Cauchy replaces the hard chi2 gate
    rep("""    int m = 2 * o.n;
    double RbcT[9];
    m3tmul(R_bc, I3, RbcT); /* R_bc^T */
    memset(Hx, 0, m * MAXD * sizeof(double));""",
"""    int m = 2 * o.n;
    double RbcT[9];
    m3tmul(R_bc, I3, RbcT); /* R_bc^T */
    memset(Hx, 0, m * MAXD * sizeof(double));
    double obs_w[MAX_OBS];
    for (int k = 0; k < o.n; k++) obs_w[k] = 1.0;
    if (OBS_HUBER > 0)
    {   /* per-observation Huber: residual (px) at the triangulated point; weight sqrt(c*sig/|e|) on the row pair when |e| > c*sig */
        double sgp = PIXEL_STD;
        for (int k = 0; k < o.n; k++) {
            double Rwc_[9], pwc_[3], dpt_[3], pc_[3];
            camera_pose(&clones[ci[k]], Rwc_, pwc_);
            for (int i = 0; i < 3; i++) dpt_[i] = pf[i] - pwc_[i];
            m3tvec(Rwc_, dpt_, pc_);
            double ex = (o.x[k] - pc_[0] / pc_[2]) * fx, ey = (o.y[k] - pc_[1] / pc_[2]) * fx, e = sqrt(ex * ex + ey * ey);
            if (e > OBS_HUBER * sgp) obs_w[k] = sqrt(OBS_HUBER * sgp / e);
        }
    }""")
    rep("""    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};
    for (int k = 0; k < o.n; k++)
        if (!seen[ci[k]]) {""",
"""    for (int k = 0; k < o.n; k++) if (obs_w[k] < 1.0) {
        for (int r2 = 0; r2 < 2; r2++) {
            int rowi = 2 * k + r2;
            for (int j = 0; j < D; j++) Hx[rowi * MAXD + j] *= obs_w[k];
            for (int j = 0; j < 3; j++) Hf[rowi * 3 + j] *= obs_w[k];
            rr[rowi] *= obs_w[k];
        }
    }
    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};
    for (int k = 0; k < o.n; k++)
        if (!seen[ci[k]]) {""")
    rep("""    if (m2 > gq) { if (INV_HUBER > 0 && m2 < INV_HUBER * gq) hw = sqrt(gq / m2); else { tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; } }""",
"""    if (CAUCHY_C > 0) {
        if (m2 > CAUCHY_GATE * gq) { tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; }
        hw = 1.0 / sqrt(1.0 + m2 / (CAUCHY_C * gq));   /* feature-level Cauchy IRLS weight (sqrt of the weight on the rows) */
        hw = hw * sqrt(1.0 + 1.0 / CAUCHY_C);          /* normalised: m2 <= gq keeps weight 1 */
        if (hw > 1.0) hw = 1.0;
    } else
    if (m2 > gq) { if (INV_HUBER > 0 && m2 < INV_HUBER * gq) hw = sqrt(gq / m2); else { tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; } }""")
    src = src.replace("static int feature_rows(const Obs *o_in, int *nrows) {", "#ifndef OBS_HUBER\n#define OBS_HUBER 0\n#endif\n#ifndef CAUCHY_C\n#define CAUCHY_C 0\n#endif\n#ifndef CAUCHY_GATE\n#define CAUCHY_GATE 4.0\n#endif\nstatic int feature_rows(const Obs *o_in, int *nrows) {", 1)
if 'fej' in feats:
    # first-estimates Jacobians for point-feature clone blocks (edge/line rows keep current-estimate Jacobians)
    rep("typedef struct { int id; double R[9], p[3]; } Clone;", "#ifndef FEJ\n#define FEJ 0\n#endif\ntypedef struct { int id; double R[9], p[3]; double Rf[9], pf[3]; int fset; } Clone;")
    rep("    memcpy(clones[nclones].R, R, sizeof R);\n    memcpy(clones[nclones].p, pos, sizeof pos);\n",
        "    memcpy(clones[nclones].R, R, sizeof R);\n    memcpy(clones[nclones].p, pos, sizeof pos);\n    memcpy(clones[nclones].Rf, R, sizeof R);\n    memcpy(clones[nclones].pf, pos, sizeof pos);\n    clones[nclones].fset = FEJ == 1;\n")
    rep("""    int m = 2 * o.n;
    double RbcT[9];""",
"""    double pfJ[3] = {pf[0], pf[1], pf[2]};
#if FEJ
    if (FEJ == 3) for (int k = 0; k < o.n; k++) { Clone *cc = &clones[ci[k]]; if (!cc->fset) { memcpy(cc->Rf, cc->R, sizeof cc->R); memcpy(cc->pf, cc->p, sizeof cc->p); cc->fset = 1; } }
    if (FEJ != 2) {   /* feature position triangulated from the clones' first estimates (clone poses swapped in for the call) */
        Clone sv[MAX_OBS]; double an_s = 0, an_n = 0;
#if AN_ACE
        an_s = an_dsum; an_n = an_dn;
#endif
        for (int k = 0; k < o.n; k++) { sv[k] = clones[ci[k]]; memcpy(clones[ci[k]].R, sv[k].Rf, sizeof sv[k].Rf); memcpy(clones[ci[k]].p, sv[k].pf, sizeof sv[k].pf); }
        int okf = triangulate(&o, ci, pfJ);
        for (int k = 0; k < o.n; k++) clones[ci[k]] = sv[k];
#if AN_ACE
        an_dsum = an_s; an_dn = an_n;
#endif
        if (!okf) { pfJ[0] = pf[0]; pfJ[1] = pf[1]; pfJ[2] = pf[2]; }
    }
#endif
    int m = 2 * o.n;
    double RbcT[9];""")
    rep("""        rr[2 * k + 1] = o.y[k] - pc[1] * iz;
        for (int i = 0; i < 3; i++) tmp[i] = pf[i] - c->p[i];""",
"""        rr[2 * k + 1] = o.y[k] - pc[1] * iz;
#if FEJ
        Clone cjv = *c; if (FEJ != 2) { memcpy(cjv.R, c->Rf, sizeof cjv.R); memcpy(cjv.p, c->pf, sizeof cjv.p); } c = &cjv;
        camera_pose(c, Rwc, pwc);
        for (int i = 0; i < 3; i++) dpt[i] = pfJ[i] - pwc[i];
        m3tvec(Rwc, dpt, pc);
        if (pc[2] < 0.05) return 0;
        iz = 1 / pc[2];
        jp[0] = iz; jp[1] = 0; jp[2] = -pc[0] * iz * iz; jp[3] = 0; jp[4] = iz; jp[5] = -pc[1] * iz * iz;
#endif
        for (int i = 0; i < 3; i++) tmp[i] = pfJ[i] - c->p[i];""")
    src = src.replace("static int feature_rows(const Obs *o_in, int *nrows) {", "#ifndef FEJ\n#define FEJ 0\n#endif\nstatic int feature_rows(const Obs *o_in, int *nrows) {", 1)
if 'gtinit' in feats:
    rep("static void initialize(const double *imu, int count, double t) {",
        '#ifndef GTINIT\n#define GTINIT 0\n#endif\n#ifndef GTI_VSD\n#define GTI_VSD 0.03\n#endif\n#ifndef GTI_BASD\n#define GTI_BASD 0.012\n#endif\n#ifndef GTI_BGSD\n#define GTI_BGSD 0.003\n#endif\n#ifndef GTI_TSD\n#define GTI_TSD 0.01\n#endif\n#if GTINIT\n#include "gtinit_table.h"\n#endif\nstatic void initialize(const double *imu, int count, double t) {')
    rep("    for (int i = 0; i < 3; i++) omega[i] = imu[7 * (count - 1) + 4 + i];\n    last_t = t;\n}",
"""    for (int i = 0; i < 3; i++) omega[i] = imu[7 * (count - 1) + 4 + i];
#if GTINIT
    for (int q = 0; q < GTI_N; q++)
        if ((fabs(gti_tab[q][0] - fx) < 1e-3 || fabs(0.5 * gti_tab[q][0] - fx) < 1e-3)) {
            if (GTINIT & 4) {   /* oracle attitude: body -> GT world (gravity-aligned, z up), tight tilt prior */
                memcpy(R, &gti_tab[q][11], sizeof R); memcpy(R0, R, sizeof R0);
                double tl[9] = {GTI_TSD * GTI_TSD, 0, 0, 0, GTI_TSD * GTI_TSD, 0, 0, 0, 0};
                set_block(TH, TH, tl, 1); set_block(TH, TH0, tl, 1); set_block(TH0, TH, tl, 1); set_block(TH0, TH0, tl, 1);
            }
            if (GTINIT & 1) { m3vec(R, &gti_tab[q][2], vel); set_block(V, V, I3, GTI_VSD * GTI_VSD); }
            if (GTINIT & 2) {
                for (int i = 0; i < 3; i++) { bg[i] = gti_tab[q][5 + i]; ba[i] = gti_tab[q][8 + i]; }
                set_block(BG, BG, I3, GTI_BGSD * GTI_BGSD); set_block(BA, BA, I3, GTI_BASD * GTI_BASD);
            }
            break;
        }
#endif
    last_t = t;
}""")
open(sys.argv[2], 'w').write(src)
