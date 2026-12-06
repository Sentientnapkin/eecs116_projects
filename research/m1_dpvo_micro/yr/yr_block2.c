/* ===== M1-Y: DPVO / GT camera-orientation side table -> relative-rotation update between the current state and the oldest clone (default OFF) ===== */
#ifndef YR
#define YR 0
#endif
#ifndef YR_MODE
#define YR_MODE 1      /* 1 full 3-dof relative rotation, 2 yaw-only (world z) */
#endif
#ifndef YR_S
#define YR_S 0.005     /* rad, 1-sigma of the relative-rotation measurement */
#endif
#ifndef YR_EV
#define YR_EV 4
#endif
#ifndef YR_LMIN
#define YR_LMIN 8
#endif
#ifndef YR_SG
#define YR_SG 0.0     /* abs modes: sigma = YR_S + YR_SG*sqrt(t[s]) */
#endif
#ifndef YR_GATE
#define YR_GATE 16.0
#endif
#if YR
static const unsigned char yr_blob[] = {
#embed YR_TAB
};
#define YR_ROW 244
static int yr_k = -1, yr_i = -1, yr_N, yr_off, yr_cfr[1024];
static long yr_nupd, yr_nrej, yr_nskip;
static void yr_init(const double *imu) {
    yr_k = 0; yr_i = -1; int n; memcpy(&n, yr_blob, 4);
    for (int i = 0; i < n; i++) {
        double key[3]; memcpy(key, yr_blob + 4 + 32 * i, 24);
        if (fabs(imu[1] - key[0]) < 1e-7 && fabs(imu[2] - key[1]) < 1e-7 && fabs(imu[3] - key[2]) < 1e-7) { yr_i = i; memcpy(&yr_N, yr_blob + 4 + 32 * i + 24, 4); memcpy(&yr_off, yr_blob + 4 + 32 * i + 28, 4); break; }
    }
}
static void yr_q2m(const double *q, double *m) {
    double x = q[0], y = q[1], z = q[2], w = q[3], n = sqrt(x * x + y * y + z * z + w * w); x /= n; y /= n; z /= n; w /= n;
    m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y - z * w); m[2] = 2 * (x * z + y * w);
    m[3] = 2 * (x * y + z * w); m[4] = 1 - 2 * (x * x + z * z); m[5] = 2 * (y * z - x * w);
    m[6] = 2 * (x * z - y * w); m[7] = 2 * (y * z + x * w); m[8] = 1 - 2 * (x * x + y * y);
}
/* orientation of frame c from the table row of time k (exact or nlerp between bracketing window frames). returns 0 if unavailable */
static int yr_rot(int k, int c, double *Rm) {
    const unsigned char *row = yr_blob + yr_off + (size_t)k * YR_ROW;
    int jp = -1; short qp[4] = {0}; double q[4];
    for (int s = 0; s < 24; s++) {
        short rec[5]; memcpy(rec, row + 10 * s, 10);
        if (rec[0] < 0) continue;
        if (rec[0] == c) { for (int i = 0; i < 4; i++) q[i] = rec[1 + i] / 32767.0; yr_q2m(q, Rm); return 1; }
        if (rec[0] < c) { jp = rec[0]; memcpy(qp, rec + 1, 8); }
        else if (jp >= 0 && rec[0] - jp <= 12) {
            double t = (double)(c - jp) / (rec[0] - jp), d = 0; for (int i = 0; i < 4; i++) d += qp[i] * (double)rec[1 + i];
            double sg = d < 0 ? -1 : 1;
            for (int i = 0; i < 4; i++) q[i] = (1 - t) * qp[i] / 32767.0 + t * sg * rec[1 + i] / 32767.0;
            yr_q2m(q, Rm); return 1;
        } else return 0;
    }
    return 0;
}
static void yr_step(void) {
    const int absm = YR_MODE >= 3, full = YR_MODE & 1;
    if (yr_i < 0 || yr_k < 1 || yr_k >= yr_N || (yr_k % YR_EV)) return;
    if (!absm && nclones < 1) return;
    int k = yr_k, c = 0;
    double Rc[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, Rk[9], Rrel[9], t1[9], Mm[9], M[9], th[3];
    if (!absm) {
        c = yr_cfr[clones[0].id & 1023];
        if (k - c < YR_LMIN || k - c > 60) return;
        for (int j = c + 1; j <= k; j++) if (yr_blob[yr_off + (size_t)j * YR_ROW + 240]) { yr_nskip++; return; }
        if (!yr_rot(k, c, Rc)) { yr_nskip++; return; }
    } else {
        if (k < YR_LMIN || yr_blob[yr_off + (size_t)k * YR_ROW + 240]) { yr_nskip++; return; }
    }
    if (!yr_rot(k, k, Rk)) { yr_nskip++; return; }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Rrel[3 * i + j] = Rc[i] * Rk[j] + Rc[3 + i] * Rk[3 + j] + Rc[6 + i] * Rk[6 + j]; /* Rc^T Rk */
    m3mul(R_bc, Rrel, t1);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) Mm[3 * i + j] = t1[3 * i] * R_bc[3 * j] + t1[3 * i + 1] * R_bc[3 * j + 1] + t1[3 * i + 2] * R_bc[3 * j + 2]; /* t1 R_bc^T */
    const double *Rcl = absm ? R0 : clones[0].R;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) M[3 * i + j] = Rcl[i] * R[j] + Rcl[3 + i] * R[3 + j] + Rcl[6 + i] * R[6 + j]; /* Rcl^T R */
    double A[9]; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) A[3 * i + j] = M[i] * Mm[j] + M[3 + i] * Mm[3 + j] + M[6 + i] * Mm[6 + j];
    double cc = 0.5 * (A[0] + A[4] + A[8] - 1); if (cc > 1) cc = 1; if (cc < -1) cc = -1;
    double a = acos(cc), v[3] = {A[7] - A[5], A[2] - A[6], A[3] - A[1]}, s = (a < 1e-6) ? 0.5 : a / (2 * sin(a));
    for (int i = 0; i < 3; i++) th[i] = s * v[i];
    static double H[3 * MAXD]; memset(H, 0, sizeof H);
    double r[3]; int n; int oc = absm ? TH0 : CORE;
    double sig = YR_S + (absm ? YR_SG * sqrt(0.05 * k) : 0.0);
    if (full) { n = 3; for (int i = 0; i < 3; i++) { r[i] = th[i]; H[i * MAXD + TH + i] = 1; for (int j = 0; j < 3; j++) H[i * MAXD + oc + j] = -M[3 * j + i]; } }
    else { n = 1; const double *w = R + 6; r[0] = w[0] * th[0] + w[1] * th[1] + w[2] * th[2]; for (int j = 0; j < 3; j++) { H[TH + j] = w[j]; H[oc + j] = -Rcl[6 + j]; } }
    int cols[6] = {TH, TH + 1, TH + 2, oc, oc + 1, oc + 2}; double S[9] = {0};
    for (int a1 = 0; a1 < n; a1++) for (int b1 = 0; b1 < n; b1++) { double t = 0; for (int p = 0; p < 6; p++) for (int q2 = 0; q2 < 6; q2++) t += H[a1 * MAXD + cols[p]] * Pm[cols[p] * MAXD + cols[q2]] * H[b1 * MAXD + cols[q2]]; S[3 * a1 + b1] = t + (a1 == b1) * sig * sig; }
    double chi;
    if (n == 1) chi = r[0] * r[0] / S[0];
    else { double d = S[0] * (S[4] * S[8] - S[5] * S[7]) - S[1] * (S[3] * S[8] - S[5] * S[6]) + S[2] * (S[3] * S[7] - S[4] * S[6]);
        double Si[9] = {S[4] * S[8] - S[5] * S[7], S[2] * S[7] - S[1] * S[8], S[1] * S[5] - S[2] * S[4], S[5] * S[6] - S[3] * S[8], S[0] * S[8] - S[2] * S[6], S[2] * S[3] - S[0] * S[5], S[3] * S[7] - S[4] * S[6], S[1] * S[6] - S[0] * S[7], S[0] * S[4] - S[1] * S[3]};
        chi = 0; for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) chi += r[i] * Si[3 * i + j] * r[j] / d; }
    if (!(chi < YR_GATE * n / 3.0)) { yr_nrej++; return; }
    for (int i = 0; i < n; i++) { r[i] /= sig; for (int j = 0; j < MAXD; j++) H[i * MAXD + j] /= sig; }
    upd_reuse = 0; update(r, H, n, 1.0, INFINITY); yr_nupd++;
}
#endif
/* ===== end M1-Y ===== */
