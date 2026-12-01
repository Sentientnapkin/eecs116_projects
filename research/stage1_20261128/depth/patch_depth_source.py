from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'builds/r4_depth_trace.c').read_text()
def rep(a,b,n=1):
 global src
 if a not in src: raise RuntimeError('missing source anchor: '+a[:80].replace('\n','\\n'))
 src=src.replace(a,b,n)
rep('''#ifndef OR
#define OR 0
#endif
''','''#ifndef OR
#define OR 0
#endif
#ifndef DEPTH_ORACLE_ON
#define DEPTH_ORACLE_ON 0
#endif
#ifndef DEPTH_USE
#define DEPTH_USE 0
#endif
#ifndef DEPTH_SIGMA_FRAC
#define DEPTH_SIGMA_FRAC 0.10
#endif
#ifndef DEPTH_SIGMA_MIN
#define DEPTH_SIGMA_MIN 0.005
#endif
#if OR && DEPTH_ORACLE_ON && DEPTH_USE
#include "depth_table.h"
static long stage1_depth_try, stage1_depth_hit, stage1_depth_miss, stage1_depth_added, stage1_depth_applied, stage1_depth_gate_reject, stage1_depth_fallback;
static int stage1_depth_suppress;
static int stage1_depth_lookup(int frame, double u640, double v480, double *z) {
    if (frame < 0 || frame >= 1200) return 0;
    double u = (u640 + 0.5) * 0.5 - 0.5, v = (v480 + 0.5) * 0.5 - 0.5;
    int x = (int)lrint(u), y = (int)lrint(v);
    if (x < 0 || x >= 320 || y < 0 || y >= 240) return 0;
    unsigned int key = ((unsigned int)frame * 240u + (unsigned int)y) * 320u + (unsigned int)x;
    size_t lo = 0, hi = STAGE1_DEPTH_ENTRY_COUNT;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (stage1_depth_entries[mid].key < key) lo = mid + 1; else hi = mid; }
    if (lo == STAGE1_DEPTH_ENTRY_COUNT || stage1_depth_entries[lo].key != key) return 0;
    *z = stage1_depth_entries[lo].zmm * 0.001;
    return *z > 0.05;
}
#endif
''')
rep('#if DEPTH_TRACE\nstatic int depth_clone_frame[4096];\n#endif','#if DEPTH_TRACE || (OR && DEPTH_ORACLE_ON && DEPTH_USE)\nstatic int depth_clone_frame[4096];\n#endif')
rep('#if DEPTH_TRACE\n    depth_clone_frame[clones[nclones].id & 4095] = frame_no;\n#endif','#if DEPTH_TRACE || (OR && DEPTH_ORACLE_ON && DEPTH_USE)\n    depth_clone_frame[clones[nclones].id & 4095] = frame_no;\n#endif')
rep('#if DEPTH_TRACE\n        memset(depth_clone_frame, 0xff, sizeof depth_clone_frame);\n#endif','#if DEPTH_TRACE || (OR && DEPTH_ORACLE_ON && DEPTH_USE)\n        memset(depth_clone_frame, 0xff, sizeof depth_clone_frame);\n#endif')
rep('#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 3))','#if OR && DEPTH_ORACLE_ON && DEPTH_USE\n#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 2))\n#else\n#define MAX_ROWS (MAX_BATCH * (2 * MAX_OBS - 3))\n#endif')
rep('''static double Hx[2 * MAX_OBS * MAXD], rr[2 * MAX_OBS], Hf[2 * MAX_OBS * 3];
static double H0P[(2 * MAX_OBS) * MAXD];''','''#if OR && DEPTH_ORACLE_ON && DEPTH_USE
#define FEATURE_ROWS_MAX (2 * MAX_OBS + 1)
#else
#define FEATURE_ROWS_MAX (2 * MAX_OBS)
#endif
static double Hx[FEATURE_ROWS_MAX * MAXD], rr[FEATURE_ROWS_MAX], Hf[FEATURE_ROWS_MAX * 3];
static double H0P[FEATURE_ROWS_MAX * MAXD];''')
# Confine state and row changes to the point-feature MSCKF path.
start=src.index('static int feature_rows(const Obs *o_in, int *nrows) {')
end=src.index('/* one EKF update for a batch of features',start)
part=src[start:end]
def prep(a,b,n=1):
 global part
 if a not in part: raise RuntimeError('missing feature_rows anchor: '+a[:80].replace('\n','\\n'))
 part=part.replace(a,b,n)
prep('''    int m = 2 * o.n;
    double RbcT[9];''','''    int m = 2 * o.n;
#if OR && DEPTH_ORACLE_ON && DEPTH_USE
    int depth_added = 0;
#endif
    double RbcT[9];''')
anchor='''    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};
'''
block='''#if OR && DEPTH_ORACLE_ON && DEPTH_USE
    if (!stage1_depth_suppress) {
        stage1_depth_try++;
        const int c0 = ci[0]; const Clone *c = &clones[c0];
        const int frame = depth_clone_frame[o.cid[0] & 4095];
        const double u640 = fx * o.x[0] + cx, v480 = fy * o.y[0] + cy;
        double zobs;
        if (stage1_depth_lookup(frame, u640, v480, &zobs)) {
            stage1_depth_hit++;
            double Rwc_[9], pwc_[3], d_[3], pc_[3], body_[3], sk_[9];
            camera_pose(c, Rwc_, pwc_);
            for (int j = 0; j < 3; j++) d_[j] = pf[j] - pwc_[j];
            m3tvec(Rwc_, d_, pc_);
            if (pc_[2] > 0.05) {
                const double sigma_pix = PIXEL_STD / fx;
                double sigma_z = DEPTH_SIGMA_FRAC * zobs;
                if (sigma_z < DEPTH_SIGMA_MIN) sigma_z = DEPTH_SIGMA_MIN;
                const double w_z = sigma_pix / sigma_z;
                const int row = m;
                memset(Hx + row * MAXD, 0, D * sizeof(double));
                rr[row] = w_z * (zobs - pc_[2]);
                for (int j = 0; j < 3; j++) Hf[row * 3 + j] = w_z * Rwc_[3 * j + 2];
                for (int j = 0; j < 3; j++) d_[j] = pf[j] - c->p[j];
                m3tvec(c->R, d_, body_); skew(body_, sk_);
                const int off = CORE + 6 * c0;
                for (int j = 0; j < 3; j++) {
                    Hx[row * MAXD + off + j] = w_z * (RbcT[6] * sk_[j] + RbcT[7] * sk_[3 + j] + RbcT[8] * sk_[6 + j]);
                    Hx[row * MAXD + off + 3 + j] = -w_z * Rwc_[3 * j + 2];
                }
                m++; depth_added = 1; stage1_depth_added++;
            } else stage1_depth_miss++;
        } else stage1_depth_miss++;
    }
#endif
'''
prep(anchor,block+anchor)
prep('''        double norm = 0, v[2 * MAX_OBS];''','''        double norm = 0, v[FEATURE_ROWS_MAX];''')
prep('''    if (m2 > gq) { if (INV_HUBER > 0 && m2 < INV_HUBER * gq) hw = sqrt(gq / m2); else { tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; } }
''','''    if (m2 > gq) {
#if OR && DEPTH_ORACLE_ON && DEPTH_USE
        if (depth_added && !stage1_depth_suppress) {
            stage1_depth_gate_reject++; stage1_depth_suppress = 1;
            int kept = feature_rows(o_in, nrows);
            stage1_depth_suppress = 0; stage1_depth_fallback++;
            return kept;
        }
#endif
        if (INV_HUBER > 0 && m2 < INV_HUBER * gq) hw = sqrt(gq / m2); else { tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; }
    }
''')
prep('''    if (*nrows + k0 > MAX_ROWS) return 0;
    for (int a = 0; a < k0; a++) {''','''    if (*nrows + k0 > MAX_ROWS) return 0;
#if OR && DEPTH_ORACLE_ON && DEPTH_USE
    if (depth_added) stage1_depth_applied++;
#endif
    for (int a = 0; a < k0; a++) {''')
src=src[:start]+part+src[end:]
rep("    or_k = 0; or_i = -1; int n; memcpy(&n, or_blob, 4);\n", "    or_k = 0; or_i = -1; int n; memcpy(&n, or_blob, 4);\n#if DEPTH_ORACLE_ON && DEPTH_USE\n    stage1_depth_try = stage1_depth_hit = stage1_depth_miss = stage1_depth_added = stage1_depth_applied = stage1_depth_gate_reject = stage1_depth_fallback = 0; stage1_depth_suppress = 0;\n#endif\n")
line='fprintf(stderr, "ORG %ld %ld %.9g ORR %ld %ld %.9g\\n",or_gtry,or_gok,or_gres,or_rtry,or_rok,or_rres); fprintf(stderr, "ORC %ld %ld %ld",or_cadds,or_cmap_bad,or_rmiss); for(int qi=0;qi<16;qi++) fprintf(stderr," %ld",or_rage[qi]); fprintf(stderr,"\\n");'
rep(line,line+'''\n#if OR && DEPTH_ORACLE_ON && DEPTH_USE
            fprintf(stderr, "DROW %ld %ld %ld %ld %ld %ld %ld\\n", stage1_depth_try, stage1_depth_hit, stage1_depth_miss, stage1_depth_added, stage1_depth_applied, stage1_depth_gate_reject, stage1_depth_fallback);
#endif''')
out=p/'builds/r4_depth_oracle.c'; out.write_text(src); print(out)
