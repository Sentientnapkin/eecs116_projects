/* ===== Track B v1: persistent frame-0 Manhattan yaw anchor from half-res edge pixels (default OFF) ===== */
#ifndef MHY
#define MHY 0
#endif
#ifndef MHY_UPD
#define MHY_UPD 1        /* 0: observe only (null test: bit-identical trajectory) */
#endif
#ifndef MHY_DBG
#define MHY_DBG 0
#endif
#ifndef MHY_N0
#define MHY_N0 40        /* anchor accumulation window (frames) */
#endif
#ifndef MHY_EV
#define MHY_EV 4         /* update period (frames) */
#endif
#ifndef MHY_PH
#define MHY_PH 2         /* frame_no % MHY_EV == MHY_PH (non-clone frames) */
#endif
#ifndef MHY_GMIN
#define MHY_GMIN 120
#endif
#ifndef MHY_NMAX
#define MHY_NMAX 320
#endif
#ifndef MHY_FRAC
#define MHY_FRAC 0.7     /* trigger: inlier share (|n.axis|<0.05) */
#endif
#ifndef MHY_PROM
#define MHY_PROM 1.3     /* trigger: yaw histogram peak / mean */
#endif
#ifndef MHY_S
#define MHY_S 0.015      /* rad, yaw measurement floor sigma */
#endif
#ifndef MHY_SN
#define MHY_SN 0.05      /* per edge pixel normal noise (rad) */
#endif
#ifndef MHY_MINROW
#define MHY_MINROW 60
#endif
#ifndef MHY_MAXSY
#define MHY_MAXSY 0.02   /* rad: skip when the data-only yaw sigma is above this */
#endif
#ifndef MHY_GATE
#define MHY_GATE 9.0
#endif
#if MHY
#define MHY_AMAX 8000
static float mh_n[MHY_NMAX][3];           /* camera-frame unit plane normals of the current frame */
static int mh_nn, mh_na, mh_state;        /* state 0 accumulating, 1 anchored, 2 rejected */
static float mh_acc[MHY_AMAX][3];
static double mh_ax[3][3];
static long mh_nupd, mh_nrej, mh_ntry;
static void mh_collect(int img) {
    const int w = IMG_W >> 1, h = IMG_H >> 1;
    const uint8_t *I = pyr[img][1];
    int n = 0;
    for (int y = 2; y < h - 2 && n < MHY_NMAX; y += 2)
        for (int x = 2; x < w - 2 && n < MHY_NMAX; x += 2) {
            const uint8_t *q = I + y * w + x;
            int gx = (q[-w + 1] + 2 * q[1] + q[w + 1]) - (q[-w - 1] + 2 * q[-1] + q[w - 1]);
            int gy = (q[w - 1] + 2 * q[w] + q[w + 1]) - (q[-w - 1] + 2 * q[-w] + q[-w + 1]);
            if (abs(gx) + abs(gy) < MHY_GMIN) continue;
            double gn = sqrt((double)gx * gx + (double)gy * gy), dx = -gy / gn, dy = gx / gn;
            double xn = (2.0 * x - cx) / fx, yn = (2.0 * y - cy) / fy;
            double a = -dy, b = dx, c = xn * dy - yn * dx, nn = sqrt(a * a + b * b + c * c);
            mh_n[n][0] = (float)(a / nn); mh_n[n][1] = (float)(b / nn); mh_n[n][2] = (float)(c / nn); n++;
        }
    mh_nn = n;
}
static void mh_world(const float *nc, double *nw) {   /* world-frame normal = R R_bc n_cam */
    double m[3], c3[3] = {nc[0], nc[1], nc[2]};
    for (int i = 0; i < 3; i++) m[i] = R_bc[3 * i] * c3[0] + R_bc[3 * i + 1] * c3[1] + R_bc[3 * i + 2] * c3[2];
    for (int i = 0; i < 3; i++) nw[i] = R[3 * i] * m[0] + R[3 * i + 1] * m[1] + R[3 * i + 2] * m[2];
}
static void mh_anchor(void) {
    double hist[360]; memset(hist, 0, sizeof hist);
    const double hp = M_PI / 2;
    for (int i = 0; i < mh_na; i++) {
        double nx = mh_acc[i][0], ny = mh_acc[i][1], nz = mh_acc[i][2], nxy = sqrt(nx * nx + ny * ny);
        if (fabs(nz) < 0.2 || nxy < 0.2) continue;
        double ph = atan2(-nx, ny); ph -= hp * floor(ph / hp);
        int b = (int)(ph / hp * 360); if (b > 359) b = 359;
        for (int d = -2; d <= 2; d++) hist[(b + d + 360) % 360] += nxy * (3 - abs(d));
    }
    int pb = 0; double tot = 0; for (int b = 0; b < 360; b++) { tot += hist[b]; if (hist[b] > hist[pb]) pb = b; }
    double prom = hist[pb] / (tot / 360 + 1e-12);
    /* circular mean of votes within +-2 deg of the peak */
    double sc = 0, ss = 0, pk = (pb + 0.5) * hp / 360;
    for (int i = 0; i < mh_na; i++) {
        double nx = mh_acc[i][0], ny = mh_acc[i][1], nz = mh_acc[i][2], nxy = sqrt(nx * nx + ny * ny);
        if (fabs(nz) < 0.2 || nxy < 0.2) continue;
        double ph = atan2(-nx, ny); ph -= hp * floor(ph / hp);
        double d = ph - pk; if (d > hp / 2) d -= hp; if (d < -hp / 2) d += hp;
        if (fabs(d) < 0.035) { sc += nxy * cos(4 * ph); ss += nxy * sin(4 * ph); }
    }
    double psi = (sc == 0 && ss == 0) ? pk : atan2(ss, sc) / 4;
    mh_ax[0][0] = cos(psi); mh_ax[0][1] = sin(psi); mh_ax[0][2] = 0;
    mh_ax[1][0] = -sin(psi); mh_ax[1][1] = cos(psi); mh_ax[1][2] = 0;
    mh_ax[2][0] = 0; mh_ax[2][1] = 0; mh_ax[2][2] = 1;
    int in = 0;
    for (int i = 0; i < mh_na; i++) {
        double mn = 9;
        for (int a = 0; a < 3; a++) { double r = fabs(mh_acc[i][0] * mh_ax[a][0] + mh_acc[i][1] * mh_ax[a][1] + mh_acc[i][2] * mh_ax[a][2]); if (r < mn) mn = r; }
        in += mn < 0.05;
    }
    double frac = mh_na ? (double)in / mh_na : 0;
    mh_state = (frac >= MHY_FRAC && prom >= MHY_PROM) ? 1 : 2;
    if (MHY_DBG) fprintf(stderr, "MH anchor n %d frac %.3f prom %.2f psi %.4f state %d\n", mh_na, frac, prom, psi, mh_state);
}
static void mh_step(int img) {
    if (mh_state == 2 || frame_no < 2) return;
    if (mh_state == 0) {
        if ((frame_no & 1) == 0 && frame_no < MHY_N0) {
            mh_collect(img);
            for (int i = 0; i < mh_nn && mh_na < MHY_AMAX; i++) { double nw[3]; mh_world(mh_n[i], nw); for (int c = 0; c < 3; c++) mh_acc[mh_na][c] = (float)nw[c]; mh_na++; }
        } else if (frame_no >= MHY_N0) mh_anchor();
        return;
    }
    if (frame_no % MHY_EV != MHY_PH) return;
    mh_collect(img); mh_ntry++;
    double I[9] = {0}, b[3] = {0}; int rows = 0;
    double RTa[3][3];
    for (int a = 0; a < 3; a++) for (int i = 0; i < 3; i++) RTa[a][i] = R[i] * mh_ax[a][0] + R[3 + i] * mh_ax[a][1] + R[6 + i] * mh_ax[a][2];
    const double s2 = 1.0 / ((double)MHY_SN * MHY_SN);
    for (int i = 0; i < mh_nn; i++) {
        double mb[3], c3[3] = {mh_n[i][0], mh_n[i][1], mh_n[i][2]};
        for (int k = 0; k < 3; k++) mb[k] = R_bc[3 * k] * c3[0] + R_bc[3 * k + 1] * c3[1] + R_bc[3 * k + 2] * c3[2];
        int ba = 0; double br = 9;
        for (int a = 0; a < 3; a++) { double r = mb[0] * RTa[a][0] + mb[1] * RTa[a][1] + mb[2] * RTa[a][2]; if (fabs(r) < fabs(br)) { br = r; ba = a; } }
        if (fabs(br) > 0.05) continue;
        double wgt = 1.0 / (1.0 + (br / 0.02) * (br / 0.02));
        double J[3] = {mb[1] * RTa[ba][2] - mb[2] * RTa[ba][1], mb[2] * RTa[ba][0] - mb[0] * RTa[ba][2], mb[0] * RTa[ba][1] - mb[1] * RTa[ba][0]};
        for (int p = 0; p < 3; p++) { b[p] += wgt * J[p] * br * s2; for (int q = 0; q < 3; q++) I[3 * p + q] += wgt * J[p] * J[q] * s2; }
        rows++;
    }
    if (rows < MHY_MINROW) { mh_nrej++; return; }
    for (int p = 0; p < 3; p++) I[4 * p] += 1.0 / (0.3 * 0.3);
    double det = I[0] * (I[4] * I[8] - I[5] * I[7]) - I[1] * (I[3] * I[8] - I[5] * I[6]) + I[2] * (I[3] * I[7] - I[4] * I[6]);
    double Ci[9] = {I[4] * I[8] - I[5] * I[7], I[2] * I[7] - I[1] * I[8], I[1] * I[5] - I[2] * I[4], I[5] * I[6] - I[3] * I[8], I[0] * I[8] - I[2] * I[6], I[2] * I[3] - I[0] * I[5], I[3] * I[7] - I[4] * I[6], I[1] * I[6] - I[0] * I[7], I[0] * I[4] - I[1] * I[3]};
    for (int k = 0; k < 9; k++) Ci[k] /= det;                 /* Info^-1 */
    double d[3]; for (int p = 0; p < 3; p++) d[p] = -(Ci[3 * p] * b[0] + Ci[3 * p + 1] * b[1] + Ci[3 * p + 2] * b[2]);
    const double *w = R + 6;
    double ry = w[0] * d[0] + w[1] * d[1] + w[2] * d[2], vy = 0;
    for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) vy += w[p] * Ci[3 * p + q] * w[q];
    if (MHY_DBG) fprintf(stderr, "MU %d rows %d ry %.4f sy %.4f\n", frame_no, rows, ry, sqrt(vy));
    if (sqrt(vy) > MHY_MAXSY) { mh_nrej++; return; }
#if MHY_UPD
    static double H[MAXD];
    memset(H, 0, sizeof H);
    for (int p = 0; p < 3; p++) H[TH + p] = w[p];
    upd_reuse = 0;
    if (update(&ry, H, 1, vy + (double)MHY_S * MHY_S, MHY_GATE)) mh_nupd++; else mh_nrej++;
#endif
}
#endif
/* ===== end Track B v1 ===== */
