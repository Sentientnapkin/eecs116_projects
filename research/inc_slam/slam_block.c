/* ===================================================================================================================
 * INC_SLAM: in-state landmarks (OpenVINS-style EKF-SLAM). Landmark = world XYZ, 3 error states in the core block
 * [SLB, SLB+3*SL_N); an inactive slot is all-zero rows/cols (like the VK padding). Delayed init (Householder/QR of the
 * feature Jacobian): top 3 rows give the landmark estimate + P_ff + P_fx, the null-space rows update the filter.
 * =================================================================================================================== */
#if INC_SLAM
#ifndef SL_MINOBS
#define SL_MINOBS 6      /* clone observations required before a track may be initialised */
#endif
#ifndef SL_PAR
#define SL_PAR 3.0       /* deg: ray parallax between the first and last observation */
#endif
#ifndef SL_DMIN
#define SL_DMIN 0.8
#endif
#ifndef SL_DMAX
#define SL_DMAX 30.0
#endif
#ifndef SL_TRY
#define SL_TRY 3         /* init attempts per clone frame */
#endif
#ifndef SL_NEW
#define SL_NEW 2         /* successful inits per clone frame */
#endif
#ifndef SL_NS
#define SL_NS 1.0        /* pixel-noise scale of the SLAM rows */
#endif
#ifndef SL_GATE
#define SL_GATE 1.0      /* x chi2(2 dof, 99%) */
#endif
#ifndef SL_NGF
#define SL_NGF 1.5       /* null-space rows of the init: gate = SL_NGF x chi2 quantile */
#endif
#ifndef SL_FAILMAX
#define SL_FAILMAX 3
#endif
#ifndef SL_PTR
#define SL_PTR 100.0     /* max trace(P_ff) at init, m^2 */
#endif
#ifndef SL_SPREAD
#define SL_SPREAD 30.0   /* px: min image distance to another landmark at init */
#endif
#ifndef SL_BORDER
#define SL_BORDER 16.0
#endif
#ifndef SL_RMAX
#define SL_RMAX 1.0      /* px: max triangulation rms residual at init */
#endif
#ifndef SL_EVERY
#define SL_EVERY 1       /* SLAM update every n-th frame */
#endif
#ifndef SL_NULL
#define SL_NULL 0        /* 1: null test: landmarks initialised in the state but never used (no null update, no track exclusion, no updates) */
#endif
#ifndef SL_UPD
#define SL_UPD 1         /* 0: initialise (null-space update) but no per-frame landmark updates */
#endif
#ifndef SL_INITUPD
#define SL_INITUPD 1     /* 1: null-space rows of the init feature update the filter */
#endif
#ifndef SL_REACQ
#define SL_REACQ 0       /* 1: a landmark whose track ended is re-acquired by ZNCC patch matching */
#endif
#ifndef SL_RPX
#define SL_RPX 1.5       /* px noise of a re-acquired measurement */
#endif
#ifndef SL_RS
#define SL_RS 8          /* half-res px search radius (max) */
#endif
#ifndef SL_RZ
#define SL_RZ 0.85
#endif
#ifndef SL_RN
#define SL_RN 2          /* re-acquisition attempts per frame */
#endif
#ifndef SL_LOSTMAX
#define SL_LOSTMAX 600   /* frames a lost landmark is kept */
#endif
#ifndef SL_INIT
#define SL_INIT 1        /* 0: never initialise (state block present, empty) */
#endif
#ifndef SL_DBG
#define SL_DBG 0
#endif
#ifndef SL_MAXAGE
#define SL_MAXAGE 100000 /* frames: recycle a landmark after this age (0 = keep) */
#endif
static int map_img;
static int sl_ninit, sl_ndrop, sl_nrej, sl_ngate, sl_nupd, sl_nact_sum, sl_frames;
static double sl_Hb[2 * SL_N * MAXD], sl_rb[2 * SL_N];
static double sl_Hx[2 * MAX_OBS * MAXD], sl_rr[2 * MAX_OBS], sl_Hf[2 * MAX_OBS * 3];

static void slam_reset(void) {
    memset(lm, 0, sizeof lm); memset(slm, 0, sizeof slm); memset(slam_flag, 0, sizeof slam_flag); memset(slam_cool, 0, sizeof slam_cool);
}
static void slam_drop(int s) { /* marginalise: drop the landmark's rows and columns (information about the rest is kept in P) */
    int c = SLC(s);
    for (int i = 0; i < 3; i++) for (int j = 0; j < D; j++) { Pm[(c + i) * MAXD + j] = 0; Pm[j * MAXD + c + i] = 0; }
    if (slm[s].tr >= 0) slam_flag[slm[s].tr] = 0;
    slm[s].on = 0; slm[s].tr = -1; lm_on[s] = 0; sl_ndrop++;
}
static int slam_nactive(void) { int n = 0; for (int s = 0; s < SL_N; s++) n += slm[s].on; return n; }

/* projection of the world point pf through the IMU pose (Rb, pb): normalized pixel prediction, A = Jpi R_bc^T (2x3), u = body-frame point */
static int slam_proj(const double *Rb, const double *pb, const double *pf, double *zp, double *A, double *u) {
    double d[3] = {pf[0] - pb[0], pf[1] - pb[1], pf[2] - pb[2]}, t[3], pc[3];
    m3tvec(Rb, d, u);
    for (int i = 0; i < 3; i++) t[i] = u[i] - p_bc[i];
    m3tvec(R_bc, t, pc);
    if (pc[2] < 0.1) return 0;
    double iz = 1 / pc[2], jp[6] = {iz, 0, -pc[0] * iz * iz, 0, iz, -pc[1] * iz * iz};
    zp[0] = pc[0] * iz; zp[1] = pc[1] * iz;
    double RbcT[9]; m3tmul(R_bc, I3, RbcT);
    for (int r2 = 0; r2 < 2; r2++) for (int cc = 0; cc < 3; cc++) A[3 * r2 + cc] = jp[3 * r2] * RbcT[cc] + jp[3 * r2 + 1] * RbcT[3 + cc] + jp[3 * r2 + 2] * RbcT[6 + cc];
    return 1;
}
/* stacked clone-observation Jacobian of feature pf: rows 2n, Hx (clone cols), Hf, rr */
static int slam_clone_jac(const Obs *o, const int *ci, const double *pf) {
    int m = 2 * o->n;
    memset(sl_Hx, 0, m * MAXD * sizeof(double));
    for (int k = 0; k < o->n; k++) {
        const Clone *c = &clones[ci[k]];
        double zp[2], A[6], u[3], sku[9];
        if (!slam_proj(c->R, c->p, pf, zp, A, u)) return 0;
        sl_rr[2 * k] = o->x[k] - zp[0]; sl_rr[2 * k + 1] = o->y[k] - zp[1];
        skew(u, sku);
        int off = CORE + 6 * ci[k];
        for (int r2 = 0; r2 < 2; r2++)
            for (int cc = 0; cc < 3; cc++) {
                double s_th = 0, s_p = 0;
                for (int t = 0; t < 3; t++) { s_th += A[3 * r2 + t] * sku[3 * t + cc]; s_p += A[3 * r2 + t] * c->R[3 * cc + t]; }
                sl_Hx[(2 * k + r2) * MAXD + off + cc] = s_th;
                sl_Hx[(2 * k + r2) * MAXD + off + 3 + cc] = -s_p;
                sl_Hf[(2 * k + r2) * 3 + cc] = s_p;
            }
    }
    return m;
}
/* Householder QR of Hf (m x 3), applied to Hx and rr; afterwards rows 0..2 of Hf are upper triangular */
static void slam_hh(int m) {
    for (int c = 0; c < 3; c++) {
        double norm = 0, v[2 * MAX_OBS];
        for (int i = c; i < m; i++) norm += sl_Hf[i * 3 + c] * sl_Hf[i * 3 + c];
        norm = sqrt(norm);
        if (norm < 1e-14) continue;
        double alpha = sl_Hf[c * 3 + c] > 0 ? -norm : norm, vn = 0;
        for (int i = c; i < m; i++) v[i] = sl_Hf[i * 3 + c];
        v[c] -= alpha;
        for (int i = c; i < m; i++) vn += v[i] * v[i];
        if (vn < 1e-30) continue;
        for (int j = c + 1; j < 3; j++) {
            double s = 0;
            for (int i = c; i < m; i++) s += v[i] * sl_Hf[i * 3 + j];
            s *= 2 / vn;
            for (int i = c; i < m; i++) sl_Hf[i * 3 + j] -= s * v[i];
        }
        sl_Hf[c * 3 + c] = alpha; for (int i = c + 1; i < m; i++) sl_Hf[i * 3 + c] = 0;
        for (int j = 0; j < D; j++) {
            double s = 0;
            for (int i = c; i < m; i++) s += v[i] * sl_Hx[i * MAXD + j];
            if (s == 0) continue;
            s *= 2 / vn;
            for (int i = c; i < m; i++) sl_Hx[i * MAXD + j] -= s * v[i];
        }
        double s = 0;
        for (int i = c; i < m; i++) s += v[i] * sl_rr[i];
        s *= 2 / vn;
        for (int i = c; i < m; i++) sl_rr[i] -= s * v[i];
    }
}
static double slam_img_dist2(int a, int b) { double dx = tracks[a].x - tracks[b].x, dy = tracks[a].y - tracks[b].y; return dx * dx + dy * dy; }

/* try to initialise track ti; returns 1 on success */
#if AN_ACE
#define SL_TRI(o,ci,pf) ({ double sd_ = an_dsum, sn_ = an_dn; int r_ = triangulate(o, ci, pf); an_dsum = sd_; an_dn = sn_; r_; })
#else
#define SL_TRI(o,ci,pf) triangulate(o, ci, pf)
#endif
static int slam_grab(int s, double px, double py);
static int slam_init_try(int ti) {
    int s = -1;
    for (int q = 0; q < SL_N; q++) if (!slm[q].on) { s = q; break; }
    if (s < 0) return 0;
    if (SL_REACQ && !slam_grab(s, tracks[ti].x, tracks[ti].y)) return 0;
    const Obs *oi = &tracks[ti].obs;
    Obs o; memset(&o, 0, sizeof o);
    int ci[MAX_OBS];
    for (int k = 0; k < oi->n; k++) {
        int c = clone_index(oi->cid[k]);
        if (c < 0) continue;
        ci[o.n] = c; o.cid[o.n] = oi->cid[k]; o.x[o.n] = oi->x[k]; o.y[o.n] = oi->y[k]; o.n++;
    }
    if (o.n < SL_MINOBS) return 0;
    double pf[3];
    if (!SL_TRI(&o, ci, pf)) return 0;
    /* quality: depth in the newest clone, parallax, residual */
    {
        double Rwc[9], pwc[3], Rwc0[9], pwc0[3], dpt[3], pc[3];
        camera_pose(&clones[ci[o.n - 1]], Rwc, pwc);
        camera_pose(&clones[ci[0]], Rwc0, pwc0);
        for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i];
        m3tvec(Rwc, dpt, pc);
        if (pc[2] < SL_DMIN || pc[2] > SL_DMAX) return 0;
        double a[3], b[3], na = 0, nb = 0, dd = 0;
        for (int i = 0; i < 3; i++) { a[i] = pwc0[i] - pf[i]; b[i] = pwc[i] - pf[i]; na += a[i] * a[i]; nb += b[i] * b[i]; dd += a[i] * b[i]; }
        double cs = dd / sqrt(na * nb + 1e-30); if (cs > 1) cs = 1; if (cs < -1) cs = -1;
        if (acos(cs) * 57.29578 < SL_PAR) return 0;
        double s2 = 0;
        for (int k = 0; k < o.n; k++) {
            double Rk[9], pk[3], dp[3], pk_[3]; camera_pose(&clones[ci[k]], Rk, pk);
            for (int i = 0; i < 3; i++) dp[i] = pf[i] - pk[i];
            m3tvec(Rk, dp, pk_);
            double ex = o.x[k] - pk_[0] / pk_[2], ey = o.y[k] - pk_[1] / pk_[2]; s2 += ex * ex + ey * ey;
        }
        if (sqrt(s2 / (2 * o.n)) * fx > SL_RMAX) return 0;
    }
    const double sigma2 = (PIXEL_STD * SL_NS / fx) * (PIXEL_STD * SL_NS / fx);
    /* A: null-space rows update the filter (gated) */
    int m = slam_clone_jac(&o, ci, pf);
    if (!m) return 0;
    slam_hh(m);
    int k0 = m - 3;
    if (!SL_NULL) {
        if (SL_INITUPD && !update(sl_rr + 3, sl_Hx + 3 * MAXD, k0, sigma2, SL_NGF * chi2_quantile(k0))) return 0;
        /* B: re-linearise at the updated state, initialise the landmark from the top 3 rows */
        for (int k = 0; k < o.n; k++) ; /* (clone indices unchanged) */
        if (!SL_TRI(&o, ci, pf)) return 0;
        m = slam_clone_jac(&o, ci, pf);
        if (!m) return 0;
        slam_hh(m);
    }
    double U[9], Ui[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) U[3 * i + j] = j >= i ? sl_Hf[3 * i + j] : 0;
    if (fabs(U[0]) < 1e-9 || fabs(U[4]) < 1e-9 || fabs(U[8]) < 1e-9) return 0;
    /* inverse of the upper-triangular U */
    Ui[0] = 1 / U[0]; Ui[4] = 1 / U[4]; Ui[8] = 1 / U[8];
    Ui[1] = -U[1] * Ui[0] * Ui[4]; Ui[5] = -U[5] * Ui[4] * Ui[8]; Ui[2] = -(U[1] * Ui[5] + U[2] * Ui[8]) * Ui[0];
    Ui[3] = Ui[6] = Ui[7] = 0;
    double df[3];
    for (int i = 0; i < 3; i++) df[i] = Ui[3 * i] * sl_rr[0] + Ui[3 * i + 1] * sl_rr[1] + Ui[3 * i + 2] * sl_rr[2];
    /* Hx1 P (3 x D), Hx1 only has clone columns */
    static double HxP[3 * MAXD];
    int cols[6 * MAX_OBS], nc = 0, seen[MAX_CLONES + 1] = {0};
    for (int k = 0; k < o.n; k++) if (!seen[ci[k]]) { seen[ci[k]] = 1; for (int q = 0; q < 6; q++) cols[nc++] = CORE + 6 * ci[k] + q; }
    for (int a = 0; a < 3; a++)
        for (int j = 0; j < D; j++) { double t = 0; for (int q = 0; q < nc; q++) t += sl_Hx[a * MAXD + cols[q]] * Pm[cols[q] * MAXD + j]; HxP[a * MAXD + j] = t; }
    double S[9], T[9], Pff[9];
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { double t = 0; for (int q = 0; q < nc; q++) t += HxP[a * MAXD + cols[q]] * sl_Hx[b * MAXD + cols[q]]; S[3 * a + b] = t + (a == b ? sigma2 : 0); }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { double t = 0; for (int q = 0; q < 3; q++) t += Ui[3 * a + q] * S[3 * q + b]; T[3 * a + b] = t; }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { double t = 0; for (int q = 0; q < 3; q++) t += T[3 * a + q] * Ui[3 * b + q]; Pff[3 * a + b] = t; }
    if (Pff[0] + Pff[4] + Pff[8] > SL_PTR || !(Pff[0] > 0 && Pff[4] > 0 && Pff[8] > 0)) { sl_nrej++; return 0; }
    int c = SLC(s);
    for (int a = 0; a < 3; a++) {
        for (int j = 0; j < D; j++) {
            double t = 0; for (int q = 0; q < 3; q++) t += Ui[3 * a + q] * HxP[q * MAXD + j];
            Pm[(c + a) * MAXD + j] = -t; Pm[j * MAXD + c + a] = -t;
        }
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) Pm[(c + a) * MAXD + c + b] = Pff[3 * a + b];
    for (int i = 0; i < 3; i++) lm[s][i] = pf[i] + df[i];
    slm[s].lost = 0; slm[s].lostf = 0;
    slm[s].on = 1; slm[s].tr = SL_NULL ? -1 : ti; slm[s].age = 0; slm[s].fail = 0; slm[s].nup = 0; slm[s].birth = frame_no; lm_on[s] = 1;
    if (!SL_NULL) slam_flag[ti] = 1;
    sl_ninit++;
    return 1;
}

/* clone frames: initialise new landmarks from the longest-lived tracks */
static void slam_manage(void) {
    if (!SL_INIT) return;
    if (SL_REACQ && slam_nactive() >= SL_N) { int w = -1; for (int s = 0; s < SL_N; s++) if (slm[s].on && slm[s].lost && frame_no - slm[s].lostf > 40 && (w < 0 || slm[s].lostf < slm[w].lostf)) w = s; if (w >= 0) slam_drop(w); }
    int nact = slam_nactive();
    if (nact >= SL_N) return;
    int tries = 0, news = 0;
    for (int want = MAX_OBS; want >= SL_MINOBS && tries < SL_TRY && news < SL_NEW && nact < SL_N; want--) {
        for (int i = 0; i < MAX_TRACKS && tries < SL_TRY && news < SL_NEW && nact < SL_N; i++) {
            Track *t = &tracks[i];
            if (!t->alive || slam_flag[i] || frame_no < slam_cool[i]) continue;
            int nobs = 0; for (int k = 0; k < t->obs.n; k++) nobs += clone_index(t->obs.cid[k]) >= 0;
            if (nobs != want) continue;
            if (t->x < SL_BORDER || t->y < SL_BORDER || t->x > IMG_W - SL_BORDER || t->y > IMG_H - SL_BORDER) continue;
            int near = 0;
            for (int s = 0; s < SL_N; s++) if (slm[s].on && slm[s].tr >= 0 && slam_img_dist2(i, slm[s].tr) < SL_SPREAD * SL_SPREAD) { near = 1; break; }
            if (near) continue;
            tries++;
            if (slam_init_try(i)) { news++; nact++; } else slam_cool[i] = frame_no + 12;
        }
    }
}


#if SL_DBG >= 2
static void slam_jac_check(int s) { /* numeric vs analytic Jacobian of the landmark projection w.r.t. [TH, P, lm] (once) */
    static int done; if (done) return; done = 1;
    double zp0[2], A[6], u[3], sku[9], zp[2], A2[6], u2[3]; slam_proj(R, pos, lm[s], zp0, A, u); skew(u, sku);
    double Han[2][9], Hnu[2][9], mx = 0;
    for (int r2 = 0; r2 < 2; r2++) for (int cc = 0; cc < 3; cc++) { double a = 0, b = 0; for (int q = 0; q < 3; q++) { a += A[3 * r2 + q] * sku[3 * q + cc]; b += A[3 * r2 + q] * R[3 * cc + q]; } Han[r2][cc] = a; Han[r2][3 + cc] = -b; Han[r2][6 + cc] = b; }
    for (int c = 0; c < 9; c++) {
        double Rs[9], ps[3], ls[3]; memcpy(Rs, R, sizeof Rs); memcpy(ps, pos, sizeof ps); memcpy(ls, lm[s], sizeof ls);
        double e = 1e-6, w[3] = {0, 0, 0};
        if (c < 3) { w[c] = e; rot_right(Rs, w); } else if (c < 6) ps[c - 3] += e; else ls[c - 6] += e;
        slam_proj(Rs, ps, ls, zp, A2, u2);
        for (int r2 = 0; r2 < 2; r2++) { Hnu[r2][c] = (zp[r2] - zp0[r2]) / e; double d = fabs(Hnu[r2][c] - Han[r2][c]); if (d > mx) mx = d; }
    }
    fprintf(stderr, "SLJAC maxerr=%.3e (h scale %.2f)\n", mx, fabs(Han[0][0]) + fabs(Han[0][6]));
}
#endif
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
#define SLAM_RESET() slam_reset()
#else
#define SLAM_RESET() ((void)0)
#endif
