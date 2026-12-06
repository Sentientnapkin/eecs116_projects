/* ===== H5 startup oracle (offline diagnostic, default OFF): inject GT body velocity / b_g / b_a at frame SU_K ===== */
#if SU
static const unsigned char su_blob[] = {
#embed SU_TAB
};
static int su_k = -1, su_i = -1, su_N, su_off;
static void su_q2m(const double *q, double *m) {
    double x = q[0], y = q[1], z = q[2], w = q[3], n = sqrt(x * x + y * y + z * z + w * w); x /= n; y /= n; z /= n; w /= n;
    m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y - z * w); m[2] = 2 * (x * z + y * w);
    m[3] = 2 * (x * y + z * w); m[4] = 1 - 2 * (x * x + z * z); m[5] = 2 * (y * z - x * w);
    m[6] = 2 * (x * z - y * w); m[7] = 2 * (y * z + x * w); m[8] = 1 - 2 * (x * x + y * y);
}
static void su_init(const double *imu) {
    su_k = 0; su_i = -1; int n; memcpy(&n, su_blob, 4);
    for (int i = 0; i < n; i++) {
        double key[3]; memcpy(key, su_blob + 4 + 32 * i, 24);
        if (fabs(imu[1] - key[0]) < 1e-7 && fabs(imu[2] - key[1]) < 1e-7 && fabs(imu[3] - key[2]) < 1e-7) {
            su_i = i; int off; memcpy(&su_N, su_blob + 4 + 32 * i + 24, 4); memcpy(&off, su_blob + 4 + 32 * i + 28, 4); su_off = 4 + 32 * n + 4 * off; break; }
    }
}
static void su_step(void) {
    if (su_i < 0 || su_k != SU_K || su_k >= su_N) return;
    float f[16]; memcpy(f, su_blob + su_off + (size_t)su_k * 64, 64);
    double q[4] = {f[3], f[4], f[5], f[6]}, Rgb[9], vg[3] = {f[7], f[8], f[9]}, vb[3];
    su_q2m(q, Rgb);
    for (int i = 0; i < 3; i++) vb[i] = Rgb[i] * vg[0] + Rgb[3 + i] * vg[1] + Rgb[6 + i] * vg[2];
    static double H[3 * MAXD];
    if (SU_MASK & 1) {
        double h[3], sk[9], r[3];
        m3tvec(R, vel, h); skew(h, sk); memset(H, 0, sizeof H);
        for (int i = 0; i < 3; i++) {
            r[i] = (vb[i] - h[i]) / SU_SV;
            for (int j = 0; j < 3; j++) { H[i * MAXD + V + j] = R[3 * j + i] / SU_SV; H[i * MAXD + TH + j] = sk[3 * i + j] / SU_SV; }
        }
        upd_reuse = 0; update(r, H, 3, 1.0, INFINITY);
    }
    for (int s = 1; s < 3; s++) if (SU_MASK >> s & 1) {
        double r[3], sg = s == 1 ? SU_SB : SU_SA; int idx = s == 1 ? BG : BA; const double *cur = s == 1 ? bg : ba;
        memset(H, 0, sizeof H);
        for (int i = 0; i < 3; i++) { r[i] = (f[10 + 3 * (s - 1) + i] - cur[i]) / sg; H[i * MAXD + idx + i] = 1.0 / sg; }
        upd_reuse = 0; update(r, H, 3, 1.0, INFINITY);
    }
}
#endif
/* ===== end H5 startup oracle ===== */
