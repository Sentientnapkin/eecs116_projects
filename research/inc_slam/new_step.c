/* ZNCC patch store (half-res 11x11, as the map module) for re-acquisition */
#define SL_PS 11
static uint8_t sl_patch[SL_N][SL_PS * SL_PS];
static double sl_off[SL_N][2];
static int sl_nreacq, sl_nlost, sl_nacq;
static int slam_grab(int s, double px, double py) {
    const int w = IMG_W >> 1, h = IMG_H >> 1, r = SL_PS / 2;
    int cx1 = (int)floor(px * 0.5 + 0.5), cy1 = (int)floor(py * 0.5 + 0.5);
    if (cx1 < r + 1 || cy1 < r + 1 || cx1 >= w - r - 1 || cy1 >= h - r - 1) return 0;
    const uint8_t *I = pyr[map_img][1];
    sl_off[s][0] = px * 0.5 - cx1; sl_off[s][1] = py * 0.5 - cy1;
    for (int v = 0; v < SL_PS; v++) for (int u = 0; u < SL_PS; u++) sl_patch[s][v * SL_PS + u] = I[(cy1 - r + v) * w + cx1 - r + u];
    return 1;
}
/* ZNCC search of landmark s's patch around the predicted pixel (pu, pv) (full res); returns 1 and the matched full-res position */
static int slam_match(int s, double pu, double pv, int S, double *ox, double *oy) {
    const int w = IMG_W >> 1, h = IMG_H >> 1, r = SL_PS / 2;
    int cu = (int)floor(pu * 0.5 + 0.5), cv = (int)floor(pv * 0.5 + 0.5);
    if (cu < r + S + 1 || cv < r + S + 1 || cu >= w - r - S - 1 || cv >= h - r - S - 1) return 0;
    const uint8_t *I = pyr[map_img][1], *t = sl_patch[s];
    double tm = 0, tn = 0;
    for (int i = 0; i < SL_PS * SL_PS; i++) tm += t[i];
    tm /= SL_PS * SL_PS;
    for (int i = 0; i < SL_PS * SL_PS; i++) { double q = t[i] - tm; tn += q * q; }
    if (tn < 1e-6 * SL_PS * SL_PS) return 0;
    tn = sqrt(tn);
    static double cc[(2 * 12 + 1) * (2 * 12 + 1)];
    int sw = 2 * S + 1, bx = 0, by = 0; double best = -2, second = -2;
    for (int dy = -S; dy <= S; dy++)
        for (int dx = -S; dx <= S; dx++) {
            double sw1 = 0, sw2 = 0, sd = 0;
            for (int j = 0; j < SL_PS; j++) {
                const uint8_t *wrow = I + (cv + dy - r + j) * w + cu + dx - r, *trow = t + j * SL_PS;
                for (int i = 0; i < SL_PS; i++) { double q = wrow[i]; sw1 += q; sw2 += q * q; sd += (trow[i] - tm) * q; }
            }
            double var = sw2 - sw1 * sw1 / (SL_PS * SL_PS);
            double z = var > 1e-6 ? sd / (tn * sqrt(var)) : -1;
            cc[(dy + S) * sw + dx + S] = z;
            if (z > best) { best = z; bx = dx; by = dy; }
        }
    for (int dy = -S; dy <= S; dy++) for (int dx = -S; dx <= S; dx++)
        if ((abs(dx - bx) > 2 || abs(dy - by) > 2) && cc[(dy + S) * sw + dx + S] > second) second = cc[(dy + S) * sw + dx + S];
    if (best < SL_RZ || best - second < 0.04) return 0;
    *ox = 2.0 * (cu + bx + sl_off[s][0]); *oy = 2.0 * (cv + by + sl_off[s][1]);
    return 1;
}

/* every frame, after tracking: landmarks whose track ended are dropped (or kept lost for re-acquisition), then one EKF update with all landmark observations */
static void slam_step(void) {
    sl_frames++;
    for (int s = 0; s < SL_N; s++) {
        if (!slm[s].on) continue;
        if (slm[s].tr >= 0 && !tracks[slm[s].tr].alive) {
            if (SL_REACQ) { slam_flag[slm[s].tr] = 0; slm[s].tr = -1; slm[s].lost = 1; slm[s].lostf = frame_no; sl_nlost++; }
            else { slam_drop(s); continue; }
        }
        if (SL_MAXAGE && slm[s].age > SL_MAXAGE) { slam_drop(s); continue; }
        if (slm[s].lost && frame_no - slm[s].lostf > SL_LOSTMAX) { slam_drop(s); continue; }
    }
    sl_nact_sum += slam_nactive();
    if (SL_NULL || !SL_UPD || (frame_no % SL_EVERY)) { for (int s = 0; s < SL_N; s++) if (slm[s].on) slm[s].age++; return; }
    const double sigma2 = (PIXEL_STD * SL_NS / fx) * (PIXEL_STD * SL_NS / fx), sigr = sqrt(sigma2);
    int k = 0, nre = 0;
    for (int s = 0; s < SL_N; s++) {
        if (!slm[s].on) continue;
        slm[s].age++;
        if (slm[s].age < 2) continue; /* initialised this frame */
        double zp[2], A[6], u[3], sku[9];
        if (!slam_proj(R, pos, lm[s], zp, A, u)) { if (!slm[s].lost && ++slm[s].fail >= SL_FAILMAX) slam_drop(s); continue; }
        double mx, my, sig_row; /* measurement (normalized) and its pixel sigma */
        skew(u, sku);
        if (slm[s].tr >= 0) { const Track *t = &tracks[slm[s].tr]; mx = (t->x - cx) / fx; my = (t->y - cy) / fy; sig_row = PIXEL_STD * SL_NS; }
        else {
            if (!SL_REACQ || nre >= SL_RN) continue;
            double pu = zp[0] * fx + cx, pv = zp[1] * fy + cy, ox, oy;
            if (pu < 8 || pv < 8 || pu > IMG_W - 8 || pv > IMG_H - 8) continue;
            /* search radius from the predicted-pixel covariance */
            { double h6[2][9]; int cl[9];
              for (int i = 0; i < 3; i++) { cl[i] = TH + i; cl[3 + i] = P + i; cl[6 + i] = SLC(s) + i; }
              for (int r2 = 0; r2 < 2; r2++) for (int cc = 0; cc < 3; cc++) { double a = 0, b = 0; for (int q = 0; q < 3; q++) { a += A[3 * r2 + q] * sku[3 * q + cc]; b += A[3 * r2 + q] * R[3 * cc + q]; } h6[r2][cc] = a; h6[r2][3 + cc] = -b; h6[r2][6 + cc] = b; }
              double v2 = 0; for (int r2 = 0; r2 < 2; r2++) for (int p = 0; p < 9; p++) for (int q = 0; q < 9; q++) v2 += h6[r2][p] * Pm[cl[p] * MAXD + cl[q]] * h6[r2][q];
              double spx = fx * sqrt(v2 * 0.5); int S = (int)ceil(3 * spx * 0.5) + 2; if (S > SL_RS) S = SL_RS;
              nre++; sl_nreacq++;
              if (!slam_match(s, pu, pv, S, &ox, &oy)) continue; }
            sl_nacq++;
            mx = (ox - cx) / fx; my = (oy - cy) / fy; sig_row = SL_RPX;
        }
        double r0 = mx - zp[0], r1 = my - zp[1], rs = sigr / (sig_row / fx);   /* rows are whitened to sigr */
        double sg2 = (sig_row / fx) * (sig_row / fx);
        double *h0 = sl_Hb + k * MAXD, *h1 = sl_Hb + (k + 1) * MAXD;
        memset(h0, 0, D * sizeof(double)); memset(h1, 0, D * sizeof(double));
        for (int r2 = 0; r2 < 2; r2++) {
            double *h = r2 ? h1 : h0;
            for (int cc = 0; cc < 3; cc++) {
                double s_th = 0, s_p = 0;
                for (int q = 0; q < 3; q++) { s_th += A[3 * r2 + q] * sku[3 * q + cc]; s_p += A[3 * r2 + q] * R[3 * cc + q]; }
                h[TH + cc] = s_th; h[P + cc] = -s_p; h[SLC(s) + cc] = s_p;
            }
        }
#if SL_DBG >= 2
        slam_jac_check(s);
#endif
        int cl[9]; for (int i = 0; i < 3; i++) { cl[i] = TH + i; cl[3 + i] = P + i; cl[6 + i] = SLC(s) + i; }
        double S[4] = {0, 0, 0, 0};
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) {
            const double *ha = sl_Hb + (k + a) * MAXD, *hb = sl_Hb + (k + b) * MAXD; double t2 = 0;
            for (int p = 0; p < 9; p++) for (int q = 0; q < 9; q++) t2 += ha[cl[p]] * Pm[cl[p] * MAXD + cl[q]] * hb[cl[q]];
            S[2 * a + b] = t2 + (a == b ? sg2 : 0);
        }
        double det = S[0] * S[3] - S[1] * S[2], m2 = (S[3] * r0 * r0 - (S[1] + S[2]) * r0 * r1 + S[0] * r1 * r1) / det;
        slm[s].lastm2 = m2;
        if (!(det > 0) || m2 > SL_GATE * 9.21) { sl_ngate++; if (!slm[s].lost && ++slm[s].fail >= SL_FAILMAX) slam_drop(s); continue; }
        slm[s].fail = 0; slm[s].nup++;
        for (int c2 = 0; c2 < D; c2++) { h0[c2] *= rs; h1[c2] *= rs; }
        sl_rb[k] = r0 * rs; sl_rb[k + 1] = r1 * rs; k += 2;
    }
    if (k) { update(sl_rb, sl_Hb, k, sigma2, INFINITY); sl_nupd += k / 2; }
#if SL_DBG
    if (frame_no % 100 == 0) {
        double sr2 = 0; int n = 0, nl = 0; for (int s = 0; s < SL_N; s++) if (slm[s].on) { sr2 += slm[s].lastm2; n++; nl += slm[s].lost; }
        fprintf(stderr, "SL f=%d act=%d lost=%d init=%d drop=%d rej=%d gate=%d upd=%d reacq=%d/%d m2avg=%.2f\n", frame_no, n, nl, sl_ninit, sl_ndrop, sl_nrej, sl_ngate, sl_nupd, sl_nacq, sl_nreacq, n ? sr2 / n : 0);
    }
#endif
}
