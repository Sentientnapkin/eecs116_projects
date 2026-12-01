"""patch_dep.py SRC.c TABLE.h OUT.c : oracle metric-depth prior for the point-feature MSCKF update (diagnostics ONLY).

Re-implements the teammate's i3 or_feat hook (gen3/research/i3/src_or.c, origin/main) on snace_vsc / r5kc:
each point feature that reaches feature_rows is re-triangulated with GT camera poses (from TABLE.h, made by
gen_tab.py; the flight is found by its first delivered IMU row). If the GT reprojection RMS is <= ODEP_REJ px,
one scalar row on the anchor (oldest in-window) clone's depth is appended before the null-space projection:
    dz = dt * exp(b) * (1 + e),  modeled sd = ODEP_SD * dt
    e ~ N(0, ODEP_IID) per feature (hash of anchor clone id + first pixel), b = ODEP_SH * g_episode + ODEP_PF * g_frame.
ODEP=0 (default) leaves the source token-identical to SRC apart from #if blocks, so it must build to the same wasm.
"""
import sys

src, tab, out = sys.argv[1:4]
s = open(src).read()
T = open(tab).read()


def rep(a, b, cnt=1, within=None):
    global s
    if within:
        i = s.index(within); j = s.index('\n}\n', i); seg = s[i:j]
        assert seg.count(a) == cnt, (a[:60], seg.count(a)); s = s[:i] + seg.replace(a, b) + s[j:]
    else:
        assert s.count(a) == cnt, (a[:60], s.count(a)); s = s.replace(a, b)


TOP = r'''
#ifndef ODEP
#define ODEP 0
#endif
#ifndef ODEP_SD
#define ODEP_SD 0.10   /* modeled relative depth sd */
#endif
#ifndef ODEP_IID
#define ODEP_IID 0.10  /* actual iid relative noise sd */
#endif
#ifndef ODEP_SH
#define ODEP_SH 0.0    /* per-episode log-scale bias sd */
#endif
#ifndef ODEP_PF
#define ODEP_PF 0.0    /* per-anchor-frame log-scale bias sd */
#endif
#ifndef ODEP_REJ
#define ODEP_REJ 2.0   /* GT reprojection RMS reject, px */
#endif
#ifndef ODEP_SEED
#define ODEP_SEED 1
#endif
#ifndef ODEP_CAL
#define ODEP_CAL 0     /* 1: remove the depth scale online: EMA of log(measured / filter depth), rows only after ODEP_CAL_N samples */
#endif
#ifndef ODEP_CAL_RATE
#define ODEP_CAL_RATE 0.02
#endif
#ifndef ODEP_CAL_N
#define ODEP_CAL_N 50
#endif
#ifndef ODEP_REL
#define ODEP_REL 0     /* 1: relative (scale-free) log-depth rows; the per-anchor-frame bias b is eliminated per frame */
#endif
#ifndef ODEP_SCN
#define ODEP_SCN 0     /* 1: actual per-pixel log sd by scene (ro 0.18, wa 0.075, fo 0.60) instead of ODEP_IID */
#endif
#ifndef ODEP_OUTP
#define ODEP_OUTP 0.0  /* outlier fraction */
#endif
#ifndef ODEP_OUTK
#define ODEP_OUTK 5.0  /* outlier sd multiplier */
#endif
#ifndef ODEP_EVERY
#define ODEP_EVERY 1   /* depth rows only for anchor frames with frame_index % ODEP_EVERY == 0 */
#endif
#ifndef ODEP_WAONLY
#define ODEP_WAONLY 0  /* depth rows only on warehouse flights */
#endif
#ifndef ODEP_VB
#define ODEP_VB 0.25   /* gate: prior variance of the eliminated frame bias b (log^2) */
#endif
#ifndef ODEP_DGATE
#define ODEP_DGATE 0.3 /* rel: drop a depth if |log(meas/filter) - frame median| > this */
#endif
#ifndef ODEP_NMIN
#define ODEP_NMIN 3    /* rel: depth features needed per anchor frame */
#endif
#define OD_XR (ODEP ? 2 : 0)
#if ODEP
#include <stdio.h>
''' + T + r'''
static int od_i = -2, od_fk = -1, od_p = 0, od_cfr[1024];
static long od_seen, od_valid, od_rows, od_tmiss, od_steps;
static double od_bep, od_cal; static long od_ncal, od_elimd;
static unsigned long long od_mix(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
static double od_gauss(unsigned long long h) { /* deterministic N(0,1) from a hash */
    unsigned long long a = od_mix(h), b = od_mix(a ^ 0x5851F42D4C957F2Dull);
    double u1 = ((a >> 11) + 0.5) / 9007199254740992.0, u2 = ((b >> 11) + 0.5) / 9007199254740992.0;
    return sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2);
}
static void od_step(double t, const double *imu, int imu_count) {
    od_steps++;
    if (od_i == -2 && imu_count > 0) {
        od_i = -1;
        for (int i = 0; i < OD_NF; i++)
            if (fabs(imu[1] - od_key[i][0]) < 1e-9 && fabs(imu[2] - od_key[i][1]) < 1e-9 && fabs(imu[3] - od_key[i][2]) < 1e-9) { od_i = i; break; }
        fprintf(stderr, "ODEP match %d\n", od_i);
        if (od_i >= 0) od_bep = od_gauss(od_mix((unsigned long long)od_i * 1000003ull + 17) ^ ((unsigned long long)ODEP_SEED << 40));
    }
    od_fk = -1;
    if (od_i < 0) return;
    const double *ft = od_ft + od_off[od_i]; int n = od_n[od_i];
    while (od_p < n && ft[od_p] < t - 1e-6) od_p++;
    if (od_p < n && fabs(ft[od_p] - t) <= 1e-6) od_fk = od_p; else od_tmiss++;
    if (od_steps % 300 == 0) fprintf(stderr, "ODEP %ld steps %ld tmiss %ld seen %ld valid %ld rows %ld elim\n", od_steps, od_tmiss, od_seen, od_valid, od_rows, od_elimd);
}
static void od_pose(int k, double *Rwc, double *pwc) { /* GT camera -> world at frame k */
    const float *f = od_cam + 7 * (size_t)(od_off[od_i] + k);
    double x = f[3], y = f[4], z = f[5], w = f[6], nn = sqrt(x * x + y * y + z * z + w * w); x /= nn; y /= nn; z /= nn; w /= nn;
    Rwc[0] = 1 - 2 * (y * y + z * z); Rwc[1] = 2 * (x * y - z * w); Rwc[2] = 2 * (x * z + y * w);
    Rwc[3] = 2 * (x * y + z * w); Rwc[4] = 1 - 2 * (x * x + z * z); Rwc[5] = 2 * (y * z - x * w);
    Rwc[6] = 2 * (x * z - y * w); Rwc[7] = 2 * (y * z + x * w); Rwc[8] = 1 - 2 * (x * x + y * y);
    pwc[0] = f[0]; pwc[1] = f[1]; pwc[2] = f[2];
}
static int od_solve3(const double *A, const double *b, double *x) {
    double d = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    if (!(fabs(d) > 1e-300)) return 0;
    double inv[9] = {A[4] * A[8] - A[5] * A[7], A[2] * A[7] - A[1] * A[8], A[1] * A[5] - A[2] * A[4],
                     A[5] * A[6] - A[3] * A[8], A[0] * A[8] - A[2] * A[6], A[2] * A[3] - A[0] * A[5],
                     A[3] * A[7] - A[4] * A[6], A[1] * A[6] - A[0] * A[7], A[0] * A[4] - A[1] * A[3]};
    for (int i = 0; i < 3; i++) x[i] = (inv[3 * i] * b[0] + inv[3 * i + 1] * b[1] + inv[3 * i + 2] * b[2]) / d;
    return 1;
}
static void od_eig3(const double *A0, double *lmin, double *lmax) { /* symmetric 3x3, cyclic Jacobi */
    double a[9]; for (int i = 0; i < 9; i++) a[i] = A0[i];
    for (int sw = 0; sw < 12; sw++)
        for (int p = 0; p < 2; p++) for (int q = p + 1; q < 3; q++) {
            double apq = a[3 * p + q]; if (fabs(apq) < 1e-300) continue;
            double th = (a[3 * q + q] - a[3 * p + p]) / (2 * apq), t = (th >= 0 ? 1 : -1) / (fabs(th) + sqrt(th * th + 1)), c = 1 / sqrt(t * t + 1), s_ = t * c;
            for (int k = 0; k < 3; k++) { double akp = a[3 * k + p], akq = a[3 * k + q]; a[3 * k + p] = c * akp - s_ * akq; a[3 * k + q] = s_ * akp + c * akq; }
            for (int k = 0; k < 3; k++) { double apk = a[3 * p + k], aqk = a[3 * q + k]; a[3 * p + k] = c * apk - s_ * aqk; a[3 * q + k] = s_ * apk + c * aqk; }
        }
    double e0 = a[0], e1 = a[4], e2 = a[8];
    *lmin = fmin(e0, fmin(e1, e2)); *lmax = fmax(e0, fmax(e1, e2));
}
/* GT-pose triangulation (midpoint LS + 3 Gauss-Newton steps on the normalized reprojection), rms residual in px; -1 failed */
static double od_tri(int n, double (*Rw)[9], double (*pw)[3], const double *x, const double *y, double *pf) {
    double A[9] = {0}, b[3] = {0};
    for (int k = 0; k < n; k++) {
        double bc[3] = {x[k], y[k], 1}, bw[3]; m3vec(Rw[k], bc, bw);
        double nn = sqrt(bw[0] * bw[0] + bw[1] * bw[1] + bw[2] * bw[2]); for (int i = 0; i < 3; i++) bw[i] /= nn;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double m = (i == j) - bw[i] * bw[j]; A[3 * i + j] += m; b[i] += m * pw[k][j]; }
    }
    double lmin, lmax; od_eig3(A, &lmin, &lmax); if (lmin < 1e-5 * lmax || !od_solve3(A, b, pf)) return -1;
    for (int it = 0; it < 3; it++) {
        double JtJ[9] = {0}, Jtr[3] = {0}, dx[3];
        for (int k = 0; k < n; k++) {
            double d[3] = {pf[0] - pw[k][0], pf[1] - pw[k][1], pf[2] - pw[k][2]}, pc[3]; m3tvec(Rw[k], d, pc);
            if (pc[2] < 0.05) return -1;
            double iz = 1 / pc[2], J[6], jp[6] = {iz, 0, -pc[0] * iz * iz, 0, iz, -pc[1] * iz * iz}, rv[2] = {x[k] - pc[0] * iz, y[k] - pc[1] * iz};
            for (int r2 = 0; r2 < 2; r2++) for (int c = 0; c < 3; c++) J[3 * r2 + c] = jp[3 * r2] * Rw[k][c] + jp[3 * r2 + 1] * Rw[k][3 + c] + jp[3 * r2 + 2] * Rw[k][6 + c];
            for (int i = 0; i < 3; i++) { Jtr[i] += J[i] * rv[0] + J[3 + i] * rv[1]; for (int j = 0; j < 3; j++) JtJ[3 * i + j] += J[i] * J[j] + J[3 + i] * J[3 + j]; }
        }
        if (!od_solve3(JtJ, Jtr, dx)) return -1;
        for (int i = 0; i < 3; i++) pf[i] += dx[i];
    }
    double s2 = 0;
    for (int k = 0; k < n; k++) {
        double d[3] = {pf[0] - pw[k][0], pf[1] - pw[k][1], pf[2] - pw[k][2]}, pc[3]; m3tvec(Rw[k], d, pc);
        if (pc[2] < 0.05) return -1;
        double ex = x[k] - pc[0] / pc[2], ey = y[k] - pc[1] / pc[2]; s2 += ex * ex + ey * ey;
    }
    return sqrt(s2 / n) * fx;
}
#endif
'''

FEAT = r'''#if ODEP
/* returns 1 when a depth row is to be added: *dz measured anchor depth, *sd its modeled sd */
static int od_feat(const Obs *o, const int *ci, int ka, double *dz, double *sd) {
    if (od_i < 0 || o->n < 2) return 0;
    double Rw[MAX_OBS][9], pw[MAX_OBS][3], g[3];
    int f0 = -1;
    for (int k = 0; k < o->n; k++) {
        int f = od_cfr[clones[ci[k]].id & 1023]; if (f < 0) return 0;
        od_pose(f, Rw[k], pw[k]); if (k == ka) f0 = f;
    }
    if (ODEP_EVERY > 1 && f0 % ODEP_EVERY) return 0;
    if (ODEP_WAONLY && od_scene[od_i] != 1) return 0;
    od_seen++;
    double rms = od_tri(o->n, Rw, pw, o->x, o->y, g);
    if (rms < 0 || rms > ODEP_REJ) return 0;
    double d[3] = {g[0] - pw[ka][0], g[1] - pw[ka][1], g[2] - pw[ka][2]}, pc[3]; m3tvec(Rw[ka], d, pc);
    double dt = pc[2];
    unsigned long long bx, by; memcpy(&bx, &o->x[ka], 8); memcpy(&by, &o->y[ka], 8);
    unsigned long long hk = od_mix(od_mix((unsigned long long)clones[ci[ka]].id + 7) ^ od_mix(bx) ^ (od_mix(by) >> 1)) ^ ((unsigned long long)ODEP_SEED << 40);
#if ODEP_REL
    { double sg = ODEP_SCN ? (od_scene[od_i] == 0 ? 0.18 : od_scene[od_i] == 1 ? 0.075 : 0.60) : ODEP_IID, g1 = od_gauss(hk + 5);
      if (ODEP_OUTP > 0 && ((od_mix(hk + 3) >> 11) + 0.5) / 9007199254740992.0 < ODEP_OUTP) g1 *= ODEP_OUTK;
      double bf = ODEP_SH * od_bep + ODEP_PF * od_gauss(od_mix((unsigned long long)f0 * 7919ull + (unsigned long long)od_i * 1000003ull + 99) ^ ((unsigned long long)ODEP_SEED << 40));
      *dz = dt * exp(bf + sg * g1); *sd = ODEP_SD; od_valid++; return 1; }
#endif
    double e = ODEP_IID * od_gauss(hk + 5);
    double b = ODEP_SH * od_bep + ODEP_PF * od_gauss(od_mix((unsigned long long)f0 * 7919ull + (unsigned long long)od_i * 1000003ull + 99) ^ ((unsigned long long)ODEP_SEED << 40));
    *dz = dt * exp(b) * (1 + e); *sd = ODEP_SD * dt; od_valid++;
    return 1;
}
#if ODEP_REL
static double od_hb[MAX_ROWS], od_bq[MAX_BATCH], od_blz[MAX_BATCH]; static int od_hg[MAX_ROWS], od_bok[MAX_BATCH], od_bgid[MAX_BATCH], od_bk[MAX_BATCH];
static long od_ndg, od_nsmall, od_lastp;
static int od_mko(const Obs *oi, Obs *o, int *ci) { /* the in-window observations, exactly as feature_rows builds them */
#if EDGE
    if (oi->edge) return 0;
#endif
    o->n = 0;
    for (int k = 0; k < oi->n; k++) { int c = clone_index(oi->cid[k]); if (c < 0) continue; ci[o->n] = c; o->cid[o->n] = oi->cid[k]; o->x[o->n] = oi->x[k]; o->y[o->n] = oi->y[k]; o->n++; }
    return o->n >= min_obs;
}
/* per batch: oracle log-depth of each point feature + its residual vs the filter's own triangulation; within each anchor
   frame drop |q - median q| > ODEP_DGATE, and keep a frame only with >= ODEP_NMIN depths (filter quantities only) */
static void od_prepass(Obs *batch, int nbatch) {
    memset(od_hg, 0xff, sizeof od_hg); memset(od_hb, 0, sizeof od_hb);
    static int cnt[MAX_CLONES + 1]; static double bpf[MAX_BATCH][3];
    for (int c = 0; c <= MAX_CLONES; c++) cnt[c] = 0;
    for (int b = 0; b < nbatch; b++) {
        od_bok[b] = 0;
        Obs o = {0}; int ci[MAX_OBS];
        if (!od_mko(&batch[b], &o, ci) || !triangulate(&o, ci, bpf[b])) continue;
        od_bok[b] = 1; for (int k = 0; k < o.n; k++) cnt[ci[k]]++;
    }
    for (int b = 0; b < nbatch; b++) {
        if (!od_bok[b]) continue;
        od_bok[b] = 0;
        Obs o = {0}; int ci[MAX_OBS]; od_mko(&batch[b], &o, ci);
        int ka = 0; for (int k = 1; k < o.n; k++) if (cnt[ci[k]] >= cnt[ci[ka]]) ka = k;
        double dz, sd; if (!od_feat(&o, ci, ka, &dz, &sd)) continue;
        const Clone *c = &clones[ci[ka]]; double Rwc[9], pwc[3], dpt[3], pc[3]; const double *pf = bpf[b];
        camera_pose(c, Rwc, pwc); for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i]; m3tvec(Rwc, dpt, pc);
        if (pc[2] < 0.05) continue;
        od_blz[b] = log(dz); od_bq[b] = od_blz[b] - log(pc[2]); od_bgid[b] = c->id; od_bk[b] = ka; od_bok[b] = 1;
    }
    static double tq[MAX_BATCH]; static int mem[MAX_BATCH], done[MAX_BATCH];
    for (int b = 0; b < nbatch; b++) done[b] = 0;
    for (int b = 0; b < nbatch; b++) {
        if (!od_bok[b] || done[b]) continue;
        int n = 0;
        for (int b2 = b; b2 < nbatch; b2++) if (od_bok[b2] && !done[b2] && od_bgid[b2] == od_bgid[b]) { mem[n] = b2; tq[n] = od_bq[b2]; n++; done[b2] = 1; }
        for (int a = 1; a < n; a++) { double v = tq[a]; int j = a - 1; while (j >= 0 && tq[j] > v) { tq[j + 1] = tq[j]; j--; } tq[j + 1] = v; }
        double med = n & 1 ? tq[n / 2] : 0.5 * (tq[n / 2 - 1] + tq[n / 2]);
        int good = 0;
        for (int k = 0; k < n; k++) { if (fabs(od_bq[mem[k]] - med) > ODEP_DGATE) { od_bok[mem[k]] = 0; od_ndg++; } else good++; }
        if (good < ODEP_NMIN) { for (int k = 0; k < n; k++) od_bok[mem[k]] = 0; od_nsmall += good; }
    }
}
/* eliminate each anchor frame's bias b: Householder on the stacked rows' b-column (od_hb) of that frame, drop the pivot row */
static int od_elim(int nrows) {
    static int idx[MAX_ROWS]; static double v[MAX_ROWS];
    for (;;) {
        int g = -1;
        for (int i = 0; i < nrows; i++) if (od_hg[i] >= 0) { g = od_hg[i]; break; }
        if (g < 0) break;
        int n = 0; double nn = 0;
        for (int i = 0; i < nrows; i++) if (od_hg[i] == g) { idx[n++] = i; nn += od_hb[i] * od_hb[i]; od_hg[i] = -2; }
        if (nn < 1e-30) continue;
        double norm = sqrt(nn), alpha = od_hb[idx[0]] > 0 ? -norm : norm, vn = 0;
        for (int k = 0; k < n; k++) v[k] = od_hb[idx[k]];
        v[0] -= alpha;
        for (int k = 0; k < n; k++) vn += v[k] * v[k];
        if (vn < 1e-30) continue;
        for (int j = 0; j < D; j++) {
            double s_ = 0; for (int k = 0; k < n; k++) s_ += v[k] * Hbig[idx[k] * MAXD + j];
            s_ *= 2 / vn; for (int k = 0; k < n; k++) Hbig[idx[k] * MAXD + j] -= s_ * v[k];
        }
        { double s_ = 0; for (int k = 0; k < n; k++) s_ += v[k] * rbig[idx[k]];
          s_ *= 2 / vn; for (int k = 0; k < n; k++) rbig[idx[k]] -= s_ * v[k]; }
        int p = idx[0]; /* the pivot row now carries all of b: remove it */
        memmove(Hbig + p * MAXD, Hbig + (p + 1) * MAXD, (size_t)(nrows - p - 1) * MAXD * sizeof(double));
        memmove(rbig + p, rbig + p + 1, (size_t)(nrows - p - 1) * sizeof(double));
        memmove(od_hb + p, od_hb + p + 1, (size_t)(nrows - p - 1) * sizeof(double));
        memmove(od_hg + p, od_hg + p + 1, (size_t)(nrows - p - 1) * sizeof(int));
        nrows--; od_elimd++;
    }
    if (od_steps % 300 == 0 && od_steps != od_lastp) { od_lastp = od_steps; fprintf(stderr, "ODEPREL dgate %ld small %ld\n", od_ndg, od_nsmall); }
    return nrows;
}
#endif
#endif
'''

DEPROW = r'''#if ODEP && ODEP_REL
    int od_hasd = od_bok[g_cur_b], od_ka = od_bk[g_cur_b]; double hbv[2 * MAX_OBS + OD_XR];
    for (int i = 0; i < m; i++) hbv[i] = 0;
    if (od_hasd) {
        const Clone *c = &clones[ci[od_ka]]; double Rwc[9], pwc[3], dpt[3], pc[3], u[3], sku[9], tmp[3], w = (PIXEL_STD / fx) / ODEP_SD;
        camera_pose(c, Rwc, pwc); for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i]; m3tvec(Rwc, dpt, pc);
        if (pc[2] < 0.05) od_hasd = 0;
        else {
            double iz = 1 / pc[2];
            for (int i = 0; i < 3; i++) tmp[i] = pf[i] - c->p[i]; m3tvec(c->R, tmp, u); skew(u, sku);
            memset(Hx + m * MAXD, 0, MAXD * sizeof(double));
            int off = CORE + 6 * ci[od_ka];
            rr[m] = w * (od_blz[g_cur_b] - log(pc[2])); hbv[m] = w;
            for (int cc = 0; cc < 3; cc++) {
                double s_th = 0, s_p = 0;
                for (int t = 0; t < 3; t++) { s_th += R_bc[3 * t + 2] * sku[3 * t + cc]; s_p += R_bc[3 * t + 2] * c->R[3 * cc + t]; }
                Hx[m * MAXD + off + cc] = w * iz * s_th; Hx[m * MAXD + off + 3 + cc] = -w * iz * s_p; Hf[m * 3 + cc] = w * iz * s_p;
            }
            m++; od_rows++;
        }
    }
#elif ODEP
    if (od_row == 1) {
        const Clone *c = &clones[ci[0]]; double Rwc[9], pwc[3], dpt[3], pc[3], u[3], sku[9], tmp[3], w = (PIXEL_STD / fx) / od_sd;
        camera_pose(c, Rwc, pwc); for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i]; m3tvec(Rwc, dpt, pc);
        for (int i = 0; i < 3; i++) tmp[i] = pf[i] - c->p[i]; m3tvec(c->R, tmp, u); skew(u, sku);
#if ODEP_CAL
        if (pc[2] > 0.1) { double lr = log(od_dz / pc[2]) - od_cal; lr = lr > 0.5 ? 0.5 : lr < -0.5 ? -0.5 : lr; od_cal += (od_ncal < 1 ? 1.0 : ODEP_CAL_RATE) * lr; od_ncal++; }
        od_dz *= exp(-od_cal);
        if (od_ncal >= ODEP_CAL_N) {
#endif
        memset(Hx + m * MAXD, 0, MAXD * sizeof(double));
        int off = CORE + 6 * ci[0];
        rr[m] = w * (od_dz - pc[2]);
        for (int cc = 0; cc < 3; cc++) {
            double s_th = 0, s_p = 0;
            for (int t = 0; t < 3; t++) { s_th += R_bc[3 * t + 2] * sku[3 * t + cc]; s_p += R_bc[3 * t + 2] * c->R[3 * cc + t]; }
            Hx[m * MAXD + off + cc] = w * s_th; Hx[m * MAXD + off + 3 + cc] = -w * s_p; Hf[m * 3 + cc] = w * s_p;
        }
        m++; od_rows++;
#if ODEP_CAL
        }
#endif
    }
#endif
'''

# 1. switches + GT table + helpers after the Track typedef (fx, R_bc, m3vec/m3tvec come before; clones too)
A1 = 'static void skew(const double *w, double *k) { /* [w]x */'
i = s.index(A1); j = s.index('\n}\n', i) + 3
s = s[:j] + TOP + s[j:]
# 2. clone -> frame index
rep('    clones[nclones].id = clone_counter++;\n',
    '    clones[nclones].id = clone_counter++;\n#if ODEP\n    od_cfr[clones[nclones].id & 1023] = od_fk;\n#endif\n')
# 3. per-step frame index + flight lookup; init() resets
ST = 'int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {\n'
rep(ST, ST + '#if ODEP\n    od_step(t, imu, imu_count);\n#endif\n')
rep('    initialized = 0;\n#if HARDEN\n    hz_last_t = -INFINITY;',
    '    initialized = 0;\n#if ODEP\n    od_i = -2; od_p = 0; od_fk = -1; od_cal = 0; od_ncal = 0;\n#endif\n#if HARDEN\n    hz_last_t = -INFINITY;')
# 4. buffers: one extra row
rep('static double Hx[2 * MAX_OBS * MAXD], rr[2 * MAX_OBS], Hf[2 * MAX_OBS * 3];',
    'static double Hx[(2 * MAX_OBS + OD_XR) * MAXD], rr[2 * MAX_OBS + OD_XR], Hf[(2 * MAX_OBS + OD_XR) * 3];')
FR = 'static int feature_rows(const Obs *o_in, int *nrows) {'
rep('        double norm = 0, v[2 * MAX_OBS];', '        double norm = 0, v[2 * MAX_OBS + OD_XR];', within=FR)
# 5. hook + depth row in feature_rows
rep(FR, FEAT + FR)
rep('    int m = 2 * o.n;\n    double RbcT[9];\n',
    '#if ODEP && !ODEP_REL\n    double od_dz = 0, od_sd = 1; int od_row = od_feat(&o, ci, 0, &od_dz, &od_sd);\n#endif\n    int m = 2 * o.n;\n    double RbcT[9];\n', within=FR)
rep('    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};\n',
    DEPROW + '    int nzc[6 * MAX_OBS], nnz = 0, seen[MAX_CLONES + 1] = {0};\n', within=FR)
# relative mode: carry the b-column through the null-space projection, add its prior to the gate, store it per stacked row,
# and eliminate b per anchor frame in build_rows
rep('        for (int i = c; i < m; i++) rr[i] -= s * v[i];\n    }\n    int k0 = m - 3;\n',
    '        for (int i = c; i < m; i++) rr[i] -= s * v[i];\n#if ODEP && ODEP_REL\n'
    '        if (od_hasd) { double sb = 0; for (int i = c; i < m; i++) sb += v[i] * hbv[i]; sb *= 2 / vn; for (int i = c; i < m; i++) hbv[i] -= sb * v[i]; }\n'
    '#endif\n    }\n    int k0 = m - 3;\n', within=FR)
rep('    if (!cholesky(Sm, k0)) return 0;\n',
    '#if ODEP && ODEP_REL\n    if (od_hasd) for (int a = 0; a < k0; a++) for (int b2 = 0; b2 < k0; b2++) Sm[a * k0 + b2] += ODEP_VB * hbv[3 + a] * hbv[3 + b2];\n#endif\n'
    '    if (!cholesky(Sm, k0)) return 0;\n', within=FR)
rep('        rbig[*nrows + a] = hw * r0[a];\n    }\n    *nrows += k0;\n',
    '        rbig[*nrows + a] = hw * r0[a];\n    }\n#if ODEP && ODEP_REL\n'
    '    for (int a = 0; a < k0; a++) { od_hb[*nrows + a] = od_hasd ? hw * hbv[3 + a] : 0; od_hg[*nrows + a] = od_hasd ? od_bgid[g_cur_b] : -1; }\n'
    '#endif\n    *nrows += k0;\n', within=FR)
BR = 'static int build_rows(Obs *batch, int nbatch) {'
rep('    int nrows = 0;\n    for (int b = 0; b < nbatch; b++) { g_cur_b = b; if (!g_dx) gflag[b] = 0; feature_rows(&batch[b], &nrows); }\n',
    '    int nrows = 0;\n#if ODEP && ODEP_REL\n    od_prepass(batch, nbatch);\n#endif\n'
    '    for (int b = 0; b < nbatch; b++) { g_cur_b = b; if (!g_dx) gflag[b] = 0; feature_rows(&batch[b], &nrows); }\n'
    '#if ODEP && ODEP_REL\n    nrows = od_elim(nrows);\n#endif\n', within=BR)
open(out, 'w').write(s)
print('ok', out)
