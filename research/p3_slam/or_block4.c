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
static void m3tmul_(const double *A, const double *B, double *C) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) C[3*i+j] = A[i]*B[j] + A[3+i]*B[3+j] + A[6+i]*B[6+j]; }
static void or_gt(int k, double *Rfb, double *pf, double *vf) {
    if (k < 0) k = 0; if (k >= or_N) k = or_N - 1;
    float f[16]; memcpy(f, or_blob + or_off + (size_t)k * 64, 64);
    double q[4] = {f[3], f[4], f[5], f[6]}, Rgb[9], d[3] = {f[0] - or_pg0[0], f[1] - or_pg0[1], f[2] - or_pg0[2]}, vg[3] = {f[7], f[8], f[9]};
    or_q2m(q, Rgb);
    if (Rfb) m3mul(or_Rfg, Rgb, Rfb);
    if (pf) m3vec(or_Rfg, d, pf);
    if (vf) m3vec(or_Rfg, vg, vf);
}
static void or_init(const double *imu0, int imu_n) {
    const double *imu = imu0; int rowtry = 0;
    or_k = 0; or_i = -1; int n; memcpy(&n, or_blob, 4);
    for (int i = 0; i < n; i++) {
        double key[3]; memcpy(key, or_blob + 4 + 32 * i, 24);
        for (rowtry = 0; rowtry < imu_n && rowtry < 12 && or_i < 0; rowtry++) { imu = imu0 + 7 * rowtry; if (fabs(imu[1] - key[0]) < 1e-7 && fabs(imu[2] - key[1]) < 1e-7 && fabs(imu[3] - key[2]) < 1e-7) or_i = i; }
        if (or_i >= 0) break;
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
static void or_upd(double *r, double *Hrows, int n) { upd_reuse = 0; update(r, Hrows, n, 1.0, INFINITY); }
static long or_dbg_n; static double or_dbg_th[3], or_dbg_bg[3], or_dbg_ba[3];
static void or_slam_step(int k);
static void or_step(void) {
    if (or_i < 0) return;
    int k = or_k;
    if (k > or_N - 1) return;
    or_slam_step(k);
    float f[16]; memcpy(f, or_blob + or_off + (size_t)(k < 0 ? 0 : k) * 64, 64);
#if OR_BG_ON
    {   /* GT gyro bias (LS-estimated offline): measurement bg = bg_gt, sigma OR_BG rad/s */
        double r[3], H[3 * MAXD]; memset(H, 0, sizeof H);
        for (int i = 0; i < 3; i++) { r[i] = ((double)f[10 + i] - bg[i]) / OR_BG; H[i * MAXD + BG + i] = 1.0 / OR_BG; }
        or_upd(r, H, 3);
    }
#endif
#if OR_BA_ON
    {   /* GT accel bias */
        double r[3], H[3 * MAXD]; memset(H, 0, sizeof H);
        for (int i = 0; i < 3; i++) { r[i] = ((double)f[13 + i] - ba[i]) / OR_BA; H[i * MAXD + BA + i] = 1.0 / OR_BA; }
        or_upd(r, H, 3);
    }
#endif
#if OR_ORI > 0
    {   /* GT orientation. 1 full (body-frame), 2 yaw only (F z), 3 tilt only (F x,y). theta = log(R^T R_gt), R_gt = R Exp(theta) */
        double Rk[9], M[9], th[3], tf[3];
        or_gt(k, Rk, 0, 0); m3tmul_(R, Rk, M);
        double c = 0.5 * (M[0] + M[4] + M[8] - 1); if (c > 1) c = 1; if (c < -1) c = -1;
        double a = acos(c), v[3] = {M[7] - M[5], M[2] - M[6], M[3] - M[1]}, s = (a < 1e-6) ? 0.5 : a / (2 * sin(a));
        for (int i = 0; i < 3; i++) th[i] = s * v[i];
        m3vec(R, th, tf);
        if (or_dbg_n++ % 200 == 0) fprintf(stderr, "ORO %d %.5f %.5f %.5f | %.5f %.5f %.5f\n", k, th[0], th[1], th[2], tf[0], tf[1], tf[2]);
        double H[3 * MAXD], r[3]; memset(H, 0, sizeof H);
#if OR_ORI == 1
        for (int i = 0; i < 3; i++) { r[i] = th[i] / OR_ORI_S; H[i * MAXD + TH + i] = 1.0 / OR_ORI_S; }
        or_upd(r, H, 3);
#else
        int c0 = (OR_ORI == 2) ? 2 : 0, c1 = (OR_ORI == 2) ? 3 : 2, n = 0;
        for (int cc = c0; cc < c1; cc++, n++) { r[n] = tf[cc] / OR_ORI_S; for (int j = 0; j < 3; j++) H[n * MAXD + TH + j] = R[3 * cc + j] / OR_ORI_S; }
        or_upd(r, H, n);
#endif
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
/* far-field / low-parallax track pruning with GT-pose triangulation. mode OR_PRUNE: 1 drop if GT depth (from newest clone) > OR_PRUNE_D m;
   2 drop if baseline/depth < OR_PRUNE_R (baseline = GT camera travel across the track); GT-triangulation failure (degenerate) counts as low parallax (drop) in mode 2, kept in mode 1 */
static long or_pn, or_pdrop;
static int or_prune(Obs *o, const int *ci) {
    if (or_i < 0 || o->n < 2) return 0;
    double Rw[MAX_OBS][9], pw[MAX_OBS][3], g[3];
    for (int k = 0; k < o->n; k++) {
        double Rb[9], pb[3], t[3]; or_gt(or_cfr[clones[ci[k]].id & 1023], Rb, pb, 0);
        m3mul(Rb, R_bc, Rw[k]); m3vec(Rb, p_bc, t); for (int i = 0; i < 3; i++) pw[k][i] = pb[i] + t[i];
    }
    double rms = or_tri(o->n, Rw, pw, o->x, o->y, g);
    double base = 0; for (int k = 1; k < o->n; k++) { double d = 0; for (int i = 0; i < 3; i++) d += (pw[k][i] - pw[0][i]) * (pw[k][i] - pw[0][i]); if (d > base) base = d; } base = sqrt(base);
    or_pn++;
    int drop = 0;
    if (OR_PRUNE == 1) { if (rms >= 0) { double dd = 0; for (int i = 0; i < 3; i++) dd += (g[i] - pw[o->n - 1][i]) * (g[i] - pw[o->n - 1][i]); drop = sqrt(dd) > OR_PRUNE_D; } }
    else if (OR_PRUNE == 2) { if (rms < 0) drop = 1; else { double dd = 0; for (int i = 0; i < 3; i++) dd += (g[i] - pw[o->n - 1][i]) * (g[i] - pw[o->n - 1][i]); drop = base / sqrt(dd) < OR_PRUNE_R; } }
    if (drop) { or_pdrop++; return -1; }
    return 0;
}

#if OR_SLAM || OR_DIAG
/* ---- P3 persistent-landmark oracle. Landmark true position g (F frame, GT-triangulated), used position L: mode 1 g+N(0,OR_SLAM_NS^2) per axis (fixed per landmark),
   mode 2 filter's own triangulation (filter clone poses) frozen at creation. Measurements: GT-projection of g (perfect re-detection) + N(0,OR_SLAM_PX^2) px. */
#define OR_NL 24
typedef struct { int on, born, id; double g[3], L[3], dep; } OrLm;
static OrLm or_lm[OR_NL]; static int or_lm_id;
static long or_f[8]; static long or_l_cre, or_l_upd, or_l_rej, or_l_vis, or_l_act; static double or_l_res, or_l_dfe;
static double or_y_sy, or_y_sp; static long or_y_n;
static void or_exp(const double *w, double *Rm) {
    double a = sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]), K[9] = {0,-w[2],w[1],w[2],0,-w[0],-w[1],w[0],0};
    double c1 = a < 1e-9 ? 1 : sin(a)/a, c2 = a < 1e-9 ? 0.5 : (1-cos(a))/(a*a), K2[9];
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) K2[3*i+j]=K[3*i]*K[j]+K[3*i+1]*K[3+j]+K[3*i+2]*K[6+j];
    for (int i=0;i<9;i++) Rm[i] = ((i%4==0)?1:0) + c1*K[i] + c2*K2[i];
}
/* pixel projection of world point L with body pose (Rb,pb); returns depth */
static double or_proj(const double *Rb, const double *pb, const double *L, double *uv) {
    double Rc[9], t[3], c[3], d[3], pc[3]; m3mul(Rb, R_bc, Rc); m3vec(Rb, p_bc, t);
    for (int i=0;i<3;i++) { c[i]=pb[i]+t[i]; d[i]=L[i]-c[i]; } m3tvec(Rc, d, pc);
    if (pc[2] < 1e-3) { uv[0]=uv[1]=1e9; return pc[2]; }
    uv[0] = fx*pc[0]/pc[2]; uv[1] = fx*pc[1]/pc[2]; return pc[2];
}
static int or_infov(const double *uv) { return fabs(uv[0]) < cx - 12 && fabs(uv[1]) < cy - 12; }
static int or_slam_new(const Obs *o, const int *ci) {
#if OR_SLAM
    or_f[0]++; if (or_i < 0 || o->n < OR_SLAM_MINOBS) return 0;
    or_f[1]++; int slot = -1; for (int i = 0; i < OR_SLAM_K; i++) if (!or_lm[i].on) { slot = i; break; }
    if (slot < 0) return 0;
    or_f[2]++; double Rw[MAX_OBS][9], pw[MAX_OBS][3], g[3], Rf[MAX_OBS][9], pf[MAX_OBS][3], gf[3];
    for (int k = 0; k < o->n; k++) {
        double Rb[9], pb[3], t[3]; or_gt(or_cfr[clones[ci[k]].id & 1023], Rb, pb, 0);
        m3mul(Rb, R_bc, Rw[k]); m3vec(Rb, p_bc, t); for (int i = 0; i < 3; i++) pw[k][i] = pb[i] + t[i];
        m3mul(clones[ci[k]].R, R_bc, Rf[k]); m3vec(clones[ci[k]].R, p_bc, t); for (int i = 0; i < 3; i++) pf[k][i] = clones[ci[k]].p[i] + t[i];
    }
    double rms = or_tri(o->n, Rw, pw, o->x, o->y, g);
    if (rms < 0 || rms > 1.0) return 0;
    or_f[3]++; double base = 0; for (int k = 1; k < o->n; k++) { double d = 0; for (int i = 0; i < 3; i++) d += (pw[k][i]-pw[0][i])*(pw[k][i]-pw[0][i]); if (d > base) base = d; } base = sqrt(base);
    double dd = 0; for (int i = 0; i < 3; i++) dd += (g[i]-pw[o->n-1][i])*(g[i]-pw[o->n-1][i]); dd = sqrt(dd);
    if (dd < OR_SLAM_DMIN || dd > OR_SLAM_DMAX || base / dd < OR_SLAM_PAR) return 0;
    or_f[4]++;
    /* must be in FOV now and separated from existing landmarks */
    double Rb[9], pb[3], uv[2], uo[2];
    or_gt(or_k, Rb, pb, 0); double z = or_proj(Rb, pb, g, uv); if (z < 1 || !or_infov(uv)) return 0;
    for (int i = 0; i < OR_SLAM_K; i++) if (or_lm[i].on) { or_proj(Rb, pb, or_lm[i].g, uo); if (hypot(uo[0]-uv[0], uo[1]-uv[1]) < OR_SLAM_SEP) return 0; }
    OrLm *l = &or_lm[slot]; l->on = 1; l->born = or_k; l->id = ++or_lm_id; l->dep = dd; memcpy(l->g, g, sizeof g);
#if OR_SLAM == 1
    for (int i = 0; i < 3; i++) l->L[i] = g[i] + OR_SLAM_NS * or_hgauss((unsigned long long)l->id * 7919ull + i + 1000003ull * or_i);
#else
    if (or_tri(o->n, Rf, pf, o->x, o->y, gf) < 0) { l->on = 0; return 0; }
    for (int i = 0; i < 3; i++) l->L[i] = gf[i];
    /* F-frame gauge: filter and GT frames differ by the filter's own error; compare in filter frame */
    double e = 0; for (int i = 0; i < 3; i++) e += (gf[i]-g[i])*(gf[i]-g[i]); or_l_dfe += sqrt(e);
#endif
    or_l_cre++; return 1;
#else
    return 0;
#endif
}
static void or_slam_step(int k) {
    double Rb[9], pb[3], tf[3];
    or_gt(k, Rb, pb, 0);
    { /* diagnostics: yaw (F z) and position error of the filter vs GT */
        double M[9], th[3]; m3tmul_(R, Rb, M);
        double c = 0.5*(M[0]+M[4]+M[8]-1); if (c>1) c=1; if (c<-1) c=-1; double a = acos(c), v[3] = {M[7]-M[5], M[2]-M[6], M[3]-M[1]}, s = (a<1e-6)?0.5:a/(2*sin(a));
        for (int i=0;i<3;i++) th[i]=s*v[i]; m3vec(R, th, tf);
        double e = 0; for (int i=0;i<3;i++) e += (pos[i]-pb[i])*(pos[i]-pb[i]);
        or_y_sy += fabs(tf[2]); or_y_sp += sqrt(e); or_y_n++;
    }
#if OR_SLAM
    for (int i = 0; i < OR_SLAM_K; i++) {
        OrLm *l = &or_lm[i]; if (!l->on) continue;
        if (k - l->born > OR_SLAM_TTL) { l->on = 0; continue; }
        if (k == l->born) continue;
        or_l_act++;
        double uv[2], uh[2], z = or_proj(Rb, pb, l->g, uv);
        if (z < 1.0 || !or_infov(uv)) continue;
        or_l_vis++;
        unsigned long long hk = (unsigned long long)l->id * 2654435761ull + (unsigned long long)k * 40503ull + 77 * (unsigned long long)or_i;
        double zm[2] = {uv[0] + OR_SLAM_PX * or_hgauss(hk), uv[1] + OR_SLAM_PX * or_hgauss(hk + 1)};
        double h0 = or_proj(R, pos, l->L, uh);
        if (h0 < 0.5) continue;
        double r[2] = {zm[0]-uh[0], zm[1]-uh[1]};
        if (hypot(r[0], r[1]) > OR_SLAM_GATE) { or_l_rej++; continue; }
        double sl = OR_SLAM_SL + OR_SLAM_SLR * l->dep;
        double sig2 = OR_SLAM_PX*OR_SLAM_PX + (fx*sl/h0)*(fx*sl/h0), sig = sqrt(sig2);
        double H[2 * MAXD]; memset(H, 0, sizeof H);
        for (int j = 0; j < 6; j++) {
            double dth[3] = {0,0,0}, dp[3] = {0,0,0}, e = 1e-5, Re[9], R2[9], p2[3], up[2], um[2], dd[2];
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                dth[0]=dth[1]=dth[2]=0; dp[0]=dp[1]=dp[2]=0; if (j < 3) dth[j] = sgn*e; else dp[j-3] = sgn*e;
                or_exp(dth, Re); m3mul(R, Re, R2); for (int q=0;q<3;q++) p2[q]=pos[q]+dp[q];
                or_proj(R2, p2, l->L, sgn > 0 ? up : um);
            }
            dd[0] = (up[0]-um[0])/(2*e); dd[1] = (up[1]-um[1])/(2*e);
            int col = (j < 3) ? TH + j : P + (j - 3);
            H[col] = dd[0]/sig; H[MAXD + col] = dd[1]/sig;
        }
        double rr2[2] = {r[0]/sig, r[1]/sig};
        or_l_res += hypot(r[0], r[1]);
        or_upd(rr2, H, 2); or_l_upd++;
    }
#endif
}
static void or_slam_report(void) { fprintf(stderr, "ORF %ld %ld %ld %ld %ld\n", or_f[0],or_f[1],or_f[2],or_f[3],or_f[4]); fprintf(stderr, "ORL cre %ld act %ld vis %ld upd %ld rej %ld res %.3f dfe %.3f | ORY %ld yaw %.5f pos %.4f\n", or_l_cre, or_l_act, or_l_vis, or_l_upd, or_l_rej, or_l_upd ? or_l_res/or_l_upd : 0.0, or_l_cre ? or_l_dfe/or_l_cre : 0.0, or_y_n, or_y_n ? or_y_sy/or_y_n : 0.0, or_y_n ? or_y_sp/or_y_n : 0.0); }
#else
static int or_slam_new(const Obs *o, const int *ci) { return 0; }
static void or_slam_step(int k) {}
static void or_slam_report(void) {}
#endif
static void or_report(void) { or_slam_report(); fprintf(stderr, "ORS %ld %ld %ld %.4f PRN %ld %ld\n", or_nfeat, or_nrep, or_nbad, or_nfeat ? or_rms_sum / or_nfeat : 0.0, or_pn, or_pdrop); }
#endif
/* ===== end stage1 ORACLE HARNESS ===== */
