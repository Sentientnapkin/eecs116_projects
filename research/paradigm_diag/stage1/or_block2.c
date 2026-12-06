/* ===== stage1 ORACLE HARNESS (offline diagnostics ONLY; embedded GT table; adapted from gen3/research/i3/tools/or_block.c) ===== */
#if OR
static const unsigned char or_blob[] = {
#embed OR_TAB
};
static double or_Rfg[9], or_pg0[3];
static int or_off, or_N;
static unsigned long long or_rng;
static double or_u01(void) { or_rng ^= or_rng << 13; or_rng ^= or_rng >> 7; or_rng ^= or_rng << 17; return ((or_rng >> 11) + 0.5) / 9007199254740992.0; }
static double or_gauss(void) { double u1 = or_u01(), u2 = or_u01(); return sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2); }
static double or_hgauss(unsigned long long h) {
    unsigned long long s = or_rng; or_rng = h * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull; if (!or_rng) or_rng = 1;
    for (int i = 0; i < 3; i++) or_u01();
    double g = or_gauss(); or_rng = s; return g;
}
static void or_q2m(const double *q, double *m) {
    double x = q[0], y = q[1], z = q[2], w = q[3], n = sqrt(x * x + y * y + z * z + w * w); x /= n; y /= n; z /= n; w /= n;
    m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y - z * w); m[2] = 2 * (x * z + y * w);
    m[3] = 2 * (x * y + z * w); m[4] = 1 - 2 * (x * x + z * z); m[5] = 2 * (y * z - x * w);
    m[6] = 2 * (x * z - y * w); m[7] = 2 * (y * z + x * w); m[8] = 1 - 2 * (x * x + y * y);
}
static void or_gt(int k, double *Rfb, double *pf, double *vf) {
    if (k < 0) k = 0; if (k >= or_N) k = or_N - 1;
    float f[16]; memcpy(f, or_blob + or_off + (size_t)k * 64, 64);
    double q[4] = {f[3], f[4], f[5], f[6]}, Rgb[9], d[3] = {f[0] - or_pg0[0], f[1] - or_pg0[1], f[2] - or_pg0[2]}, vg[3] = {f[7], f[8], f[9]};
    or_q2m(q, Rgb);
    if (Rfb) m3mul(or_Rfg, Rgb, Rfb);
    if (pf) m3vec(or_Rfg, d, pf);
    if (vf) m3vec(or_Rfg, vg, vf);
}
static void or_init(const double *imu) {
    or_k = 0; or_i = -1; int n; memcpy(&n, or_blob, 4);
    for (int i = 0; i < n; i++) {
        double key[3]; memcpy(key, or_blob + 4 + 32 * i, 24);
        if (fabs(imu[1] - key[0]) < 1e-7 && fabs(imu[2] - key[1]) < 1e-7 && fabs(imu[3] - key[2]) < 1e-7) { or_i = i; break; }
    }
    if (or_i < 0) { fprintf(stderr, "ORX nomatch\n"); return; }
    int off; memcpy(&or_N, or_blob + 4 + 32 * or_i + 24, 4); memcpy(&off, or_blob + 4 + 32 * or_i + 28, 4);
    int hdr = 4 + 32 * n; or_off = hdr + 4 * off;
    float f[16]; memcpy(f, or_blob + or_off, 64);
    double q[4] = {f[3], f[4], f[5], f[6]}, Rgb[9], u[3], A[9];
    or_q2m(q, Rgb); u[0] = Rgb[6]; u[1] = Rgb[7]; u[2] = Rgb[8];
    align_to_z(u, A);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) or_Rfg[3 * i + j] = A[3 * i] * Rgb[3 * j] + A[3 * i + 1] * Rgb[3 * j + 1] + A[3 * i + 2] * Rgb[3 * j + 2];
    for (int i = 0; i < 3; i++) or_pg0[i] = f[i];
    or_rng = 0x2545F4914F6CDD1Dull ^ ((unsigned long long)(or_i + 1) * 1000003ull) ^ ((unsigned long long)OR_SEED << 32); if (!or_rng) or_rng = 7;
    for (int i = 0; i < 8; i++) or_u01();
}
static double or_H[3 * MAXD];
static void or_step(void) {
    if (or_i < 0) return;
    int k = or_k;
#if OR_VEL_ON
    if (k >= OR_VEL_T0 && (k - OR_VEL_T0) % OR_VEL_EV == 0) {
        double Rk[9], vk[3], vb[3], z[3], h[3], sk[9], r[3];
        or_gt(k, Rk, 0, vk); m3tvec(Rk, vk, vb);
        for (int i = 0; i < 3; i++) z[i] = vb[i] + OR_VEL * or_gauss();
        m3tvec(R, vel, h); skew(h, sk);
        memset(or_H, 0, sizeof or_H);
        for (int i = 0; i < 3; i++) {
            r[i] = (z[i] - h[i]) / OR_VEL;
            for (int j = 0; j < 3; j++) { or_H[i * MAXD + V + j] = R[3 * j + i] / OR_VEL; or_H[i * MAXD + TH + j] = sk[3 * i + j] / OR_VEL; }
        }
        upd_reuse = 0;
        update(r, or_H, 3, 1.0, INFINITY);
    }
#endif
}
/* GT-pose triangulation of a feature track (positions in F), rms reprojection residual in px (-1: failed) */
static double or_tri(int n, double (*Rw)[9], double (*pw)[3], const double *x, const double *y, double *pf) {
    double A[9] = {0}, b[3] = {0};
    for (int k = 0; k < n; k++) {
        double bc[3] = {x[k], y[k], 1}, bw[3]; m3vec(Rw[k], bc, bw);
        double nn = sqrt(bw[0] * bw[0] + bw[1] * bw[1] + bw[2] * bw[2]); for (int i = 0; i < 3; i++) bw[i] /= nn;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double m = (i == j) - bw[i] * bw[j]; A[3 * i + j] += m; b[i] += m * pw[k][j]; }
    }
    double lmin, lmax; sym3_eig_minmax(A, &lmin, &lmax); if (lmin < 1e-5 * lmax || !solve3(A, b, pf)) return -1;
    for (int it = 0; it < 3; it++) {
        double JtJ[9] = {0}, Jtr[3] = {0}, dx[3];
        for (int k = 0; k < n; k++) {
            double d[3] = {pf[0] - pw[k][0], pf[1] - pw[k][1], pf[2] - pw[k][2]}, pc[3]; m3tvec(Rw[k], d, pc);
            if (pc[2] < 0.05) return -1;
            double iz = 1 / pc[2], J[6], jp[6] = {iz, 0, -pc[0] * iz * iz, 0, iz, -pc[1] * iz * iz}, rv[2] = {x[k] - pc[0] * iz, y[k] - pc[1] * iz};
            for (int r2 = 0; r2 < 2; r2++) for (int c = 0; c < 3; c++) J[3 * r2 + c] = jp[3 * r2] * Rw[k][c] + jp[3 * r2 + 1] * Rw[k][3 + c] + jp[3 * r2 + 2] * Rw[k][6 + c];
            for (int i = 0; i < 3; i++) { Jtr[i] += J[i] * rv[0] + J[3 + i] * rv[1]; for (int j = 0; j < 3; j++) JtJ[3 * i + j] += J[i] * J[j] + J[3 + i] * J[3 + j]; }
        }
        if (!solve3(JtJ, Jtr, dx)) return -1;
        for (int i = 0; i < 3; i++) pf[i] += dx[i];
    }
    double s = 0;
    for (int k = 0; k < n; k++) {
        double d[3] = {pf[0] - pw[k][0], pf[1] - pw[k][1], pf[2] - pw[k][2]}, pc[3]; m3tvec(Rw[k], d, pc);
        if (pc[2] < 0.05) return -1;
        double ex = x[k] - pc[0] / pc[2], ey = y[k] - pc[1] / pc[2]; s += ex * ex + ey * ey;
    }
    return sqrt(s / n) * fx;
}
/* feature hook: replace the pixel coordinates (normalised) of every track that GT-triangulates by GT-reprojected coords + N(0,OR_COR_PX^2) px.
   return 1 if replaced, 0 untouched (GT triangulation failed or rms > OR_COR_REJ with OR_COR_DROP=0 keeps original; DROP=1 drops) , -1 drop */
static long or_nfeat, or_nrep, or_nbad; static double or_rms_sum;
static int or_feat(Obs *o, const int *ci) {
    if (or_i < 0 || o->n < 2) return 0;
    double Rw[MAX_OBS][9], pw[MAX_OBS][3], g[3];
    for (int k = 0; k < o->n; k++) {
        double Rb[9], pb[3], t[3]; or_gt(or_cfr[clones[ci[k]].id & 1023], Rb, pb, 0);
        m3mul(Rb, R_bc, Rw[k]); m3vec(Rb, p_bc, t); for (int i = 0; i < 3; i++) pw[k][i] = pb[i] + t[i];
    }
    double rms = or_tri(o->n, Rw, pw, o->x, o->y, g);
    or_nfeat++;
    if (rms < 0) return 0;
    or_rms_sum += rms;
    if (rms > OR_COR_REJ) { or_nbad++; return OR_COR_DROP ? -1 : 0; }
    unsigned long long hk = ((unsigned long long)(o->tid + 7) * 1315423911ull) ^ ((unsigned long long)o->cid[0] * 2654435761ull) ^ ((unsigned long long)OR_SEED << 40);
    for (int k = 0; k < o->n; k++) {
        double d[3] = {g[0] - pw[k][0], g[1] - pw[k][1], g[2] - pw[k][2]}, pc[3]; m3tvec(Rw[k], d, pc);
        if (pc[2] < 0.05) return 0;
        o->x[k] = pc[0] / pc[2] + OR_COR_PX / fx * or_hgauss(hk + 2 * k + 11);
        o->y[k] = pc[1] / pc[2] + OR_COR_PX / fx * or_hgauss(hk + 2 * k + 12);
    }
    or_nrep++;
    return 1;
}
static void or_report(void) { fprintf(stderr, "ORS %ld %ld %ld %.4f\n", or_nfeat, or_nrep, or_nbad, or_nfeat ? or_rms_sum / or_nfeat : 0.0); }
#endif
/* ===== end stage1 ORACLE HARNESS ===== */
