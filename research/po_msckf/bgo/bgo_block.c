/* ===== PO bias oracle (offline diagnostic, default OFF): inject smooth true gyro bias every BGO_EV frames ===== */
#ifndef BGO
#define BGO 0
#endif
#ifndef BGO_S
#define BGO_S 0.002   /* rad/s */
#endif
#ifndef BGO_EV
#define BGO_EV 4
#endif
#ifndef BGO_MASK
#define BGO_MASK 7    /* bit i: inject axis i (body frame); 7 = all */
#endif
#if BGO
static const unsigned char bgo_blob[] = {
#embed BGO_TAB
};
static int bgo_k = -1, bgo_i = -1, bgo_N, bgo_off;
static void bgo_init(const double *imu) {
    bgo_k = 0; bgo_i = -1; int n; memcpy(&n, bgo_blob, 4);
    for (int i = 0; i < n; i++) {
        double key[3]; memcpy(key, bgo_blob + 4 + 32 * i, 24);
        if (fabs(imu[1] - key[0]) < 1e-7 && fabs(imu[2] - key[1]) < 1e-7 && fabs(imu[3] - key[2]) < 1e-7) { bgo_i = i; memcpy(&bgo_N, bgo_blob + 4 + 32 * i + 24, 4); memcpy(&bgo_off, bgo_blob + 4 + 32 * i + 28, 4); break; }
    }
}
static void bgo_step(void) {
    if (bgo_i < 0 || bgo_k < 1 || bgo_k >= bgo_N || (bgo_k % BGO_EV)) return;
    float b[3]; memcpy(b, bgo_blob + bgo_off + (size_t)bgo_k * 12, 12);
    static double H[3 * MAXD]; double r[3]; int n = 0;
    memset(H, 0, sizeof H);
    for (int i = 0; i < 3; i++) if (BGO_MASK >> i & 1) { r[n] = (b[i] - bg[i]) / BGO_S; H[n * MAXD + BG + i] = 1.0 / BGO_S; n++; }
    if (!n) return;
    upd_reuse = 0; update(r, H, n, 1.0, INFINITY);
}
#endif
/* ===== end PO bias oracle ===== */
