"""mkri.py SRC DST : SRC (snace_vsc family, e.g. paradigm_diag/stage1b/src/base.c) -> DST with a default-off RIEKF switch
(right-invariant error state on SE_2(3): theta_w (left perturbation), dv, dp in invariant form for the IMU state, all clones, R0 and VK).
RIEKF=0 : bit-exact with SRC.  Needs COVPROP=1, ITER_UPD=1, UPD_LR=0 (the snace_vsc configuration)."""
import sys
src=open(sys.argv[1]).read()
def rep(old,new,cnt=1):
    global src
    assert src.count(old)==cnt,(old[:70],src.count(old))
    src=src.replace(old,new)
HELP=r'''
#ifndef RIEKF
#define RIEKF 0
#endif
#if RIEKF
/* ---- RIEKF: right-invariant error state. P is stored for xi = (theta_w, dv, dp, bg, ba, theta0_w, dvk, clones (theta_w, dp)) with
 * R_true = Exp(theta_w) R, v_true = Exp(theta_w) v + dv, p_true = Exp(theta_w) p + dp (same for clones, R0, VK).  Standard (right, body) error
 * = M xi: theta_b = R^T theta_w, dv_std = dv - [v]x theta_w, dp_std = dp - [p]x theta_w. ---- */
static int ri_pre; /* 1: the rows of H are already in invariant coordinates (feature rows) */
static double cp_v0[3], cp_p0[3];
static void ri_cross(const double *a, const double *b, double *c) { c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0]; }
/* one row h (std coordinates) -> invariant coordinates, in place */
static void ri_conv_row(double *h) {
    double c1[3], c2[3], c3[3], t[3], t0[3];
    ri_cross(h + V, vel, c1); ri_cross(h + P, pos, c2); ri_cross(h + VK, vk_nom, c3);
    for (int j = 0; j < 3; j++) {
        t[j] = R[3 * j] * h[TH] + R[3 * j + 1] * h[TH + 1] + R[3 * j + 2] * h[TH + 2];
        t0[j] = R0[3 * j] * h[TH0] + R0[3 * j + 1] * h[TH0 + 1] + R0[3 * j + 2] * h[TH0 + 2];
    }
    for (int j = 0; j < 3; j++) { h[TH + j] = t[j] - c1[j] - c2[j] - (VKC ? c3[j] : 0.0); h[TH0 + j] = t0[j]; }
    for (int c = 0; c < nclones; c++) {
        int o = CORE + 6 * c; double cp[3], tt[3];
        ri_cross(h + o + 3, clones[c].p, cp);
        for (int j = 0; j < 3; j++) tt[j] = clones[c].R[3 * j] * h[o] + clones[c].R[3 * j + 1] * h[o + 1] + clones[c].R[3 * j + 2] * h[o + 2];
        for (int j = 0; j < 3; j++) h[o + j] = tt[j] - cp[j];
    }
}
#define RI_H0(H0p, K0) do { for (int a_ = 0; a_ < (K0); a_++) ri_conv_row((double *)((H0p) + a_ * MAXD)); } while (0)
static void ri_left(double *Rm, const double *w) { double e[9], t[9]; exp_so3(w, e); m3mul(e, Rm, t); memcpy(Rm, t, sizeof t); }
static void ri_inject(const double *dx) {
    double e[9], t[3], ec[9];
    exp_so3(dx + TH, e);
    ri_left(R, dx + TH);
    m3vec(e, vel, t); for (int i = 0; i < 3; i++) vel[i] = t[i] + dx[V + i];
    m3vec(e, pos, t); for (int i = 0; i < 3; i++) pos[i] = t[i] + dx[P + i];
    for (int i = 0; i < 3; i++) { bg[i] += dx[BG + i]; ba[i] += dx[BA + i]; }
#if LV_BGC
    for (int i = 0; i < 3; i++) { if (bg[i] > LV_BGMAX) bg[i] = LV_BGMAX; if (bg[i] < -LV_BGMAX) bg[i] = -LV_BGMAX; }
#endif
    ri_left(R0, dx + TH0);
    if (VKC) { m3vec(e, vk_nom, t); for (int i = 0; i < 3; i++) vk_nom[i] = t[i] + dx[VK + i]; }
    for (int c = 0; c < nclones; c++) {
        int o = CORE + 6 * c;
        exp_so3(dx + o, ec);
        ri_left(clones[c].R, dx + o);
        m3vec(ec, clones[c].p, t);
        for (int i = 0; i < 3; i++) clones[c].p[i] = t[i] + dx[o + 3 + i];
    }
}
/* P set in standard coordinates (D == CORE) -> invariant coordinates: P <- T P T^T, T = M^-1 */
static void ri_init_convert(void) {
    static double T[CORE * CORE], TP[CORE * CORE];
    double sv[9], sp[9], svR[9], spR[9];
    memset(T, 0, sizeof T);
    for (int i = 0; i < CORE; i++) T[i * CORE + i] = 1;
    skew(vel, sv); skew(pos, sp); m3mul(sv, R, svR); m3mul(sp, R, spR);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        T[(TH + i) * CORE + TH + j] = R[3 * i + j]; T[(V + i) * CORE + TH + j] = svR[3 * i + j]; T[(P + i) * CORE + TH + j] = spR[3 * i + j];
        T[(TH0 + i) * CORE + TH0 + j] = R0[3 * i + j];
    }
    for (int i = 0; i < CORE; i++) for (int j = 0; j < CORE; j++) { double s = 0; for (int k = 0; k < CORE; k++) s += T[i * CORE + k] * Pm[k * MAXD + j]; TP[i * CORE + j] = s; }
    for (int i = 0; i < CORE; i++) for (int j = 0; j < CORE; j++) { double s = 0; for (int k = 0; k < CORE; k++) s += TP[i * CORE + k] * T[j * CORE + k]; Pm[i * MAXD + j] = s; }
}
/* leading 15x15 of P in standard coordinates (diagnostics) */
static void ri_pstd15(double *out) {
    double M[15 * 15], MP[15 * 15], sv[9], sp[9];
    memset(M, 0, sizeof M);
    for (int i = 0; i < 15; i++) M[i * 15 + i] = 1;
    skew(vel, sv); skew(pos, sp);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { M[(TH + i) * 15 + TH + j] = R[3 * j + i]; M[(V + i) * 15 + TH + j] = -sv[3 * i + j]; M[(P + i) * 15 + TH + j] = -sp[3 * i + j]; }
    for (int i = 0; i < 15; i++) for (int j = 0; j < 15; j++) { double s = 0; for (int k = 0; k < 15; k++) s += M[i * 15 + k] * Pm[k * MAXD + j]; MP[i * 15 + j] = s; }
    for (int i = 0; i < 15; i++) for (int j = 0; j < 15; j++) { double s = 0; for (int k = 0; k < 15; k++) s += MP[i * 15 + k] * M[j * 15 + k]; out[i * 15 + j] = s; }
}
#else
#define RI_H0(H0p, K0) do { } while (0)
#define ri_init_convert() do { } while (0)
#endif
'''
rep("/* apply an error-state correction to the nominal state (orientation errors on the right) */\nstatic void inject(const double *dx) {\n",
    HELP+"/* apply an error-state correction to the nominal state (orientation errors on the right) */\nstatic void inject(const double *dx) {\n#if RIEKF\n    ri_inject(dx); return;\n#endif\n")
# update(): convert H unless already invariant
rep("    return update_lr(r, H, k, noise, gate, 0);\n#endif\n#if F_REUSE",
    "    return update_lr(r, H, k, noise, gate, 0);\n#endif\n#if RIEKF\n    { static double Hc[MAXK * MAXD]; if (!ri_pre) { for (int a = 0; a < k; a++) { memcpy(Hc + a * MAXD, H + a * MAXD, D * sizeof(double)); ri_conv_row(Hc + a * MAXD); } H = Hc; } }\n#endif\n#if F_REUSE")
# msckf_update (ITER_UPD==1 variant): rows already invariant
rep("    if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);",
    "#if RIEKF\n    ri_pre = 1;\n#endif\n    if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);\n#if RIEKF\n    ri_pre = 0;\n#endif")
# feature rows
rep("    const double *H0 = Hx + NC * MAXD, *r0 = rr + NC;\n    if (k0 < 1) return 0;\n",
    "    const double *H0 = Hx + NC * MAXD, *r0 = rr + NC;\n    if (k0 < 1) return 0;\n    RI_H0(H0, k0);\n", 2)
rep("    const double *H0 = Hx + 3 * MAXD, *r0 = rr + 3;\n", "    const double *H0 = Hx + 3 * MAXD, *r0 = rr + 3;\n    if (k0 > 0) RI_H0(H0, k0);\n")
# covariance propagation
PC=r'''
#if RIEKF
/* invariant covariance propagation over one frame (frame-mean rates): theta_w+ = theta_w - DT Rm bg;
 * dv+ = dv + Cv theta_w - DT Rb ba - DT v+ x (Rm bg);  dp+ = dp + DT dv + Cp theta_w - hd Rb ba - DT p+ x (Rm bg);
 * Cv = [v+ - v0]x - DT [Rb a]x (= -DT [g]x), Cp = [p+ - p0 - DT v0]x - hd [Rb a]x.  Noise: gyro q on theta_w enters dv, dp through [v+]x, [p+]x. */
static void ri_propagate_cov(void) {
    double DT = cp_dt;
    if (DT <= 0) return;
    double a[3], Ra[3], dRh[9], Rm[9], hw[3], dv[3], dp[3], Cv[9], Cp[9], sk[9], skRa[9], Rb[9];
    for (int i = 0; i < 3; i++) { a[i] = cp_a[i] / DT; hw[i] = 0.5 * cp_w[i]; }
    memcpy(Rb, cp_R, sizeof Rb);
    m3vec(Rb, a, Ra); skew(Ra, skRa);
    exp_so3(hw, dRh); m3mul(cp_R, dRh, Rm);
    for (int i = 0; i < 3; i++) { dv[i] = vel[i] - cp_v0[i]; dp[i] = pos[i] - cp_p0[i] - DT * cp_v0[i]; }
    const double hd = 0.5 * DT * DT;
    skew(dv, Cv); skew(dp, Cp);
    for (int i = 0; i < 9; i++) { Cv[i] -= DT * skRa[i]; Cp[i] -= hd * skRa[i]; }
    (void)sk;
    for (int pass = 0; pass < 2; pass++) {
        int rs = pass == 0 ? MAXD : 1, cs = pass == 0 ? 1 : MAXD;
        for (int c = 0; c < D; c++) {
            double th[3], v[3], p[3], gb[3], ab[3], rg[3], rab[3], cv[3], cpp[3];
            for (int i = 0; i < 3; i++) {
                th[i] = Pm[(TH + i) * rs + c * cs]; v[i] = Pm[(V + i) * rs + c * cs]; p[i] = Pm[(P + i) * rs + c * cs];
                gb[i] = Pm[(BG + i) * rs + c * cs]; ab[i] = Pm[(BA + i) * rs + c * cs];
            }
            m3vec(Rm, gb, rg); m3vec(Rb, ab, rab);
            ri_cross(vel, rg, cv); ri_cross(pos, rg, cpp);
            for (int i = 0; i < 3; i++) {
                Pm[(TH + i) * rs + c * cs] = th[i] - DT * rg[i];
                Pm[(V + i) * rs + c * cs] = v[i] + Cv[3 * i] * th[0] + Cv[3 * i + 1] * th[1] + Cv[3 * i + 2] * th[2] - DT * rab[i] - DT * cv[i];
                Pm[(P + i) * rs + c * cs] = p[i] + DT * v[i] + Cp[3 * i] * th[0] + Cp[3 * i + 1] * th[1] + Cp[3 * i + 2] * th[2] - hd * rab[i] - DT * cpp[i];
            }
        }
    }
    double q_th = GYRO_NOISE * GYRO_NOISE * cp_q, q_v = ACCEL_NOISE * ACCEL_NOISE * cp_q;
    double q_bg = GYRO_BIAS_WALK * GYRO_BIAS_WALK * DT, q_ba = ACCEL_BIAS_WALK * ACCEL_BIAS_WALK * DT;
    double X[3][9], I9[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    memcpy(X[0], I9, sizeof I9); skew(vel, X[1]); skew(pos, X[2]);
    const int base[3] = {TH, V, P};
    for (int ia = 0; ia < 3; ia++) for (int ib = 0; ib < 3; ib++)
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
            double s = 0;
            for (int k = 0; k < 3; k++) s += X[ia][3 * i + k] * X[ib][3 * j + k];
            Pm[(base[ia] + i) * MAXD + base[ib] + j] += q_th * s;
        }
    for (int i = 0; i < 3; i++) {
        Pm[(V + i) * MAXD + V + i] += q_v;
        Pm[(BG + i) * MAXD + BG + i] += q_bg; Pm[(BA + i) * MAXD + BA + i] += q_ba;
    }
}
#endif
'''
rep("static double cp_dt, cp_w[3], cp_a[3], cp_R[9], cp_q;\nstatic void propagate_cov(void) {\n    double DT = cp_dt;\n    if (DT <= 0) return;\n",
    "static double cp_dt, cp_w[3], cp_a[3], cp_R[9], cp_q;\n"+PC+"static void propagate_cov(void) {\n    double DT = cp_dt;\n    if (DT <= 0) return;\n#if RIEKF\n    ri_propagate_cov(); return;\n#endif\n")
rep("memcpy(cp_R, R, sizeof cp_R); }", "memcpy(cp_R, R, sizeof cp_R);\n#if RIEKF\n        memcpy(cp_v0, vel, sizeof vel); memcpy(cp_p0, pos, sizeof pos);\n#endif\n    }")
# init
rep("    for (int i = 0; i < 3; i++) omega[i] = imu[7 * (count - 1) + 4 + i];\n    last_t = t;\n}", "    for (int i = 0; i < 3; i++) omega[i] = imu[7 * (count - 1) + 4 + i];\n    last_t = t;\n    ri_init_convert();\n}")
rep("set_block(BA, BA, I3, ACCEL_BIAS_MAX * ACCEL_BIAS_MAX / 3);\n    nclones = 0;", "set_block(BA, BA, I3, ACCEL_BIAS_MAX * ACCEL_BIAS_MAX / 3);\n    ri_init_convert();\n    nclones = 0;", 2)
open(sys.argv[2],'w').write(src)
