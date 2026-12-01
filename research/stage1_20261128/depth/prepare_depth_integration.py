from pathlib import Path
p=Path(__file__).resolve().parent; src=(p/'builds/r4_depth_trace.c').read_text()
# The whole feature is conditional on OR, and additionally disabled with DEPTH_USE=0 for the active-off control.
needle='''#ifndef OR
#define OR 0
#endif
'''
repl='''#ifndef OR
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
static long stage1_depth_try, stage1_depth_hit, stage1_depth_miss, stage1_depth_added;
static int stage1_depth_lookup(int frame, double u640, double v480, int tid, double *z) {
    if (frame < 0 || frame >= 1200 || tid < -1) return 0;
    double u = (u640 + 0.5) * 0.5 - 0.5, v = (v480 + 0.5) * 0.5 - 0.5;
    int x = (int)lrint(u), y = (int)lrint(v);
    if (x < 0 || x >= 320 || y < 0 || y >= 240) return 0;
    unsigned int key = ((unsigned int)frame * 240u + (unsigned int)y) * 320u + (unsigned int)x;
    size_t lo = 0, hi = STAGE1_DEPTH_ENTRY_COUNT;
    while (lo < hi) { size_t mid = lo + (hi - lo) / 2; if (stage1_depth_entries[mid].key < key) lo = mid + 1; else hi = mid; }
    double best = 1e9; size_t found = STAGE1_DEPTH_ENTRY_COUNT;
    for (size_t q = lo; q < STAGE1_DEPTH_ENTRY_COUNT && stage1_depth_entries[q].key == key; q++) {
        double du = u - stage1_depth_entries[q].uq * 0.001, dv = v - stage1_depth_entries[q].vq * 0.001;
        double e = du * du + dv * dv;
        if (e < best) { best = e; found = q; }
    }
    if (found == STAGE1_DEPTH_ENTRY_COUNT || best > 0.15 * 0.15) return 0;
    *z = stage1_depth_entries[found].zmm * 0.001;
    return *z > 0.05;
}
#endif
'''
assert needle in src; src=src.replace(needle,repl,1)
# frame map needed for lookups, recorded at actual clone creation, independent of GT pose values.
src=src.replace('#if DEPTH_TRACE\nstatic int depth_clone_frame[4096];\n#endif', '#if DEPTH_TRACE || (OR && DEPTH_ORACLE_ON && DEPTH_USE)\nstatic int depth_clone_frame[4096];\n#endif',1)
src=src.replace('#if DEPTH_TRACE\n    depth_clone_frame[clones[nclones].id & 4095] = frame_no;\n#endif', '#if DEPTH_TRACE || (OR && DEPTH_ORACLE_ON && DEPTH_USE)\n    depth_clone_frame[clones[nclones].id & 4095] = frame_no;\n#endif',1)
src=src.replace('#if DEPTH_TRACE\n        memset(depth_clone_frame, 0xff, sizeof depth_clone_frame);\n#endif', '#if DEPTH_TRACE || (OR && DEPTH_ORACLE_ON && DEPTH_USE)\n        memset(depth_clone_frame, 0xff, sizeof depth_clone_frame);\n#endif',1)
# Increase feature row workspaces only when the active depth row is compiled in; OR=0 remains same-size.
needle='static double Hx[2 * MAX_OBS * MAXD], rr[2 * MAX_OBS], Hf[2 * MAX_OBS * 3];\nstatic double H0P[(2 * MAX_OBS) * MAXD];'
repl='''#if OR && DEPTH_ORACLE_ON && DEPTH_USE
#define FEATURE_ROWS_MAX (2 * MAX_OBS + 1)
#else
#define FEATURE_ROWS_MAX (2 * MAX_OBS)
#endif
static double Hx[FEATURE_ROWS_MAX * MAXD], rr[FEATURE_ROWS_MAX], Hf[FEATURE_ROWS_MAX * 3];
static double H0P[FEATURE_ROWS_MAX * MAXD];'''
assert needle in src; src=src.replace(needle,repl,1)
# In feature_rows only, allocate one extra Householder work row and append the independent z measurement after pixel rows.
start=src.index('static int feature_rows(const Obs *o_in, int *nrows) {'); end=src.index('/* one EKF update for a batch of features',start)
part=src[start:end]
part=part.replace('double norm = 0, v[2 * MAX_OBS];','double norm = 0, v[FEATURE_ROWS_MAX];',1)
needle='''    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};
'''
repl='''#if OR && DEPTH_ORACLE_ON && DEPTH_USE
    stage1_depth_try++;
    {
        const int c0 = ci[0]; const Clone *c = &clones[c0];
        const int frame = depth_clone_frame[o.cid[0] & 4095];
        const double u640 = fx * o.x[0] + cx, v480 = fy * o.y[0] + cy;
        double zobs;
        if (stage1_depth_lookup(frame, u640, v480, o_in->tid, &zobs)) {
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
                rr[row] = w_z * (zobs - pc_[2]);
                for (int j = 0; j < 3; j++) Hf[row * 3 + j] = w_z * Rwc_[3 * j + 2];
                for (int j = 0; j < 3; j++) d_[j] = pf[j] - c->p[j];
                m3tvec(c->R, d_, body_); skew(body_, sk_);
                const int off = CORE + 6 * c0;
                for (int j = 0; j < 3; j++) {
                    Hx[row * MAXD + off + j] = w_z * (RbcT[6] * sk_[j] + RbcT[7] * sk_[3 + j] + RbcT[8] * sk_[6 + j]);
                    Hx[row * MAXD + off + 3 + j] = -w_z * Rwc_[3 * j + 2];
                }
                m++; stage1_depth_added++;
            } else stage1_depth_miss++;
        } else stage1_depth_miss++;
    }
#endif
    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};
'''
assert needle in part; part=part.replace(needle,repl,1)
src=src[:start]+part+src[end:]
# log counters only after final per-flight GT diagnostic frame; this is diagnostics-only, no measurement input dependency.
needle='''            fprintf(stderr, "\\nORV %d %ld %ld %ld\\n", or_i, or_vlook, or_vtry, or_vok); fprintf(stderr, "ORG %ld %ld %.9g ORR %ld %ld %.9g\\n",or_gtry,or_gok,or_gres,or_rtry,or_rok,or_rres); fprintf(stderr, "ORC %ld %ld %ld",or_cadds,or_cmap_bad,or_rmiss); for(int qi=0;qi<16;qi++) fprintf(stderr," %ld",or_rage[qi]); fprintf(stderr,"\\n");
'''
repl='''            fprintf(stderr, "\\nORV %d %ld %ld %ld\\n", or_i, or_vlook, or_vtry, or_vok); fprintf(stderr, "ORG %ld %ld %.9g ORR %ld %ld %.9g\\n",or_gtry,or_gok,or_gres,or_rok,or_rok,or_rres); fprintf(stderr, "ORC %ld %ld %ld",or_cadds,or_cmap_bad,or_rmiss); for(int qi=0;qi<16;qi++) fprintf(stderr," %ld",or_rage[qi]); fprintf(stderr,"\\n");
#if OR && DEPTH_ORACLE_ON && DEPTH_USE
            fprintf(stderr, "DROW %ld %ld %ld %ld\\n", stage1_depth_try, stage1_depth_hit, stage1_depth_miss, stage1_depth_added);
#endif
'''
# Preserve exact existing ORG/ORR formatting except add DROW (avoid edit typo via separate insertion).
line='fprintf(stderr, "ORG %ld %ld %.9g ORR %ld %ld %.9g\\n",or_gtry,or_gok,or_gres,or_rtry,or_rok,or_rres); fprintf(stderr, "ORC %ld %ld %ld",or_cadds,or_cmap_bad,or_rmiss); for(int qi=0;qi<16;qi++) fprintf(stderr," %ld",or_rage[qi]); fprintf(stderr,"\\n");'
assert line in src
src=src.replace(line,line+'''\n#if OR && DEPTH_ORACLE_ON && DEPTH_USE
            fprintf(stderr, "DROW %ld %ld %ld %ld\\n", stage1_depth_try, stage1_depth_hit, stage1_depth_miss, stage1_depth_added);
#endif''',1)
# count successful table hits separately (lookup success can still fail positive-depth check)
src=src.replace('''        if (stage1_depth_lookup(frame, u640, v480, o_in->tid, &zobs)) {
            double Rwc_''','''        if (stage1_depth_lookup(frame, u640, v480, o_in->tid, &zobs)) {
            stage1_depth_hit++;
            double Rwc_''',1)
(p/'builds/r4_depth_oracle.c').write_text(src)
print(p/'builds/r4_depth_oracle.c')
