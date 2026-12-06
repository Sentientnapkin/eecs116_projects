"""mkvtsrc.py NET.c BASE.c OUT.c : splice the scalar vt net (mkvt.py) + a per-frame IMU/gray/attitude history ring into a fc2-derived base (SN=1 build).
sn_do(0) then runs the whole net synchronously from the ring (frames a=b-5, b, c=a-5, causal IMU means at a-20..b, causal gravity EMA)."""
import sys, re
net, base, out = [open(p).read() for p in sys.argv[1:3]] + [None]; net = open(sys.argv[1]).read(); s = open(sys.argv[2]).read()
HIST = r'''
/* ===== velnet_traj: history ring + vt net host ===== */
typedef struct { float g[3300]; double Rc[9], Vi[3], fm[3], gm[3], gw[3]; } vt_slot_t;
static vt_slot_t vt_ring[32]; static int vt_n, vt_ia, vt_ib; static double vt_Rc[9], vt_Vi[3], vt_tprev, vt_gwe[3]; static int vt_have;
static void vt_hist_reset(void) { vt_n = 0; vt_have = 0; memset(vt_Rc, 0, sizeof vt_Rc); vt_Rc[0] = vt_Rc[4] = vt_Rc[8] = 1; memset(vt_Vi, 0, sizeof vt_Vi); vt_ia = vt_ib = 0; }
static void vt_hist_push(const uint8_t *frame, const double *imu, int n) {
    vt_slot_t *sl = &vt_ring[vt_n & 31]; double fs[3] = {0, 0, 0}, gs[3] = {0, 0, 0};
    for (int r = 0; r < n; r++) {
        const double *row = imu + 7 * r;
        double dt = vt_have ? row[0] - vt_tprev : 0.005, w[3] = {row[4] * dt, row[5] * dt, row[6] * dt}, dR[9], Rn[9];
        vt_have = 1; vt_tprev = row[0];
        lc_exp(w, dR); m3mul(vt_Rc, dR, Rn); memcpy(vt_Rc, Rn, sizeof Rn);
        for (int i = 0; i < 3; i++) { vt_Vi[i] += (vt_Rc[3 * i] * row[1] + vt_Rc[3 * i + 1] * row[2] + vt_Rc[3 * i + 2] * row[3]) * dt; fs[i] += row[1 + i]; gs[i] += row[4 + i]; }
    }
    for (int i = 0; i < 3; i++) { sl->fm[i] = n ? fs[i] / n : 0; sl->gm[i] = n ? gs[i] / n : 0; }
    memcpy(sl->Rc, vt_Rc, sizeof vt_Rc); memcpy(sl->Vi, vt_Vi, sizeof vt_Vi);
    for (int i = 0; i < 3; i++) { double rf = vt_Rc[3 * i] * sl->fm[0] + vt_Rc[3 * i + 1] * sl->fm[1] + vt_Rc[3 * i + 2] * sl->fm[2]; vt_gwe[i] = vt_n == 0 ? rf : (1 - VT_EMA) * vt_gwe[i] + VT_EMA * rf; }
    double nn = sqrt(vt_gwe[0] * vt_gwe[0] + vt_gwe[1] * vt_gwe[1] + vt_gwe[2] * vt_gwe[2]) + 1e-12; for (int i = 0; i < 3; i++) sl->gw[i] = vt_gwe[i] / nn;
    sn_gray(frame, sl->g); vt_n++;
}
static void vt_rel(const vt_slot_t *a, const vt_slot_t *x, double *Rb, double *Rc) { /* Rb = Ra^T Rx ; Rc = Rbc^T Rb Rbc */
    double T_[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double s = 0; for (int q = 0; q < 3; q++) s += a->Rc[3 * q + i] * x->Rc[3 * q + j]; Rb[3 * i + j] = s; }
    m3tmul(R_bc, Rb, T_); m3mul(T_, R_bc, Rc);
}
static void vt_run(void) {
    int ib = vt_ib, ia = ib - LC_K, ic = ia - LC_K; if (ia < 0) ia = 0; if (ic < 0) ic = 0;
    const vt_slot_t *A = &vt_ring[ia & 31], *B = &vt_ring[ib & 31], *C = &vt_ring[ic & 31]; double Rb[9], Rb2[9];
    vt_rel(A, B, Rb, vt_Rab); vt_rel(A, C, Rb2, vt_Rac);
    vt_g[0] = A->g; vt_g[1] = B->g; vt_g[2] = C->g; vt_fx = fx; vt_cx = cx; vt_cy = cy;
    for (int i = 0; i < 3; i++) {
        vt_vec[i] = (float)(A->fm[i] / 9.81); vt_vec[3 + i] = (float)A->gm[i]; vt_vec[6 + i] = (float)(B->fm[i] / 9.81); vt_vec[9 + i] = (float)B->gm[i];
        double dv = A->Rc[i] * (B->Vi[0] - A->Vi[0]) + A->Rc[3 + i] * (B->Vi[1] - A->Vi[1]) + A->Rc[6 + i] * (B->Vi[2] - A->Vi[2]);
        vt_vec[12 + i] = (float)(dv / (0.05 * 5 * 1 * 1 * 9.81));
    }
    double tr = (Rb[0] + Rb[4] + Rb[8] - 1) / 2; tr = tr < -1 + 1e-6 ? -1 + 1e-6 : tr > 1 - 1e-6 ? 1 - 1e-6 : tr;
    double th = acos(tr), w[3] = {Rb[7] - Rb[5], Rb[2] - Rb[6], Rb[3] - Rb[1]}, kk = th / (2 * sin(th) + 1e-6);
    for (int i = 0; i < 3; i++) vt_vec[15 + i] = (float)(w[i] * kk);
    vt_vec[18] = (float)(fx / 100.0);
    for (int k = -4; k <= 1; k++) {
        int f = ia + LC_K * k; if (f < 0) f = 0; const vt_slot_t *S = &vt_ring[f & 31]; float *o = vt_imu + 6 * (k + 4);
        for (int i = 0; i < 3; i++) { o[i] = (float)(S->fm[i] / 9.81); o[3 + i] = (float)S->gm[i]; }
    }
    for (int i = 0; i < 3; i++) {
        vt_imu[36 + i] = (float)(A->Rc[i] * A->gw[0] + A->Rc[3 + i] * A->gw[1] + A->Rc[6 + i] * A->gw[2]);
        vt_imu[39 + i] = (float)(B->Rc[i] * B->gw[0] + B->Rc[3 + i] * B->gw[1] + B->Rc[6 + i] * B->gw[2]);
    }
    vt_prep(); vt_forward();
}
static void lc_apply(void);
static int sn_do(int k) {
    if (k == 0) { if (!ns_have5) return 0; vt_run(); }
    if (k == SN_STEPS - 1) { for (int i = 0; i < 6; i++) lc_out[6 + i] = vt_out[i]; lc_apply(); lc_next = 6; }
    return 1;
}
'''
HDR = '#ifndef VT_EMA\n#define VT_EMA 0.0102\n#endif\n#include <math.h>\n'
i = s.index('static void lc_apply(void);\nstatic int sn_do(int k) {'); j = s.index('#endif\nstatic int ns_do(int k) {', i)
s = s[:i] + HDR + net + HIST + s[j:]
s = re.sub(r'static const double sn_costtab\[9\] = \{[^}]*\};', 'static const double sn_costtab[9] = {VT_COST, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000};', s)
s = s.replace('#define SN_STEPS 9', '#define SN_STEPS 9\n#ifndef VT_COST\n#define VT_COST 12e6\n#endif', 1)
s = s.replace('static void lc_begin(const uint8_t *frame, const double *imu, int n) { /* frame 0 (init step) */', 'static void lc_begin(const uint8_t *frame, const double *imu, int n) { /* frame 0 (init step) */\n    vt_ia = vt_n - 1;', 1)
assert 'if (lc_frame == LC_K) {\n            memcpy(lc_fm[1]' in s
s = s.replace('if (lc_frame == LC_K) {\n            memcpy(lc_fm[1]', 'if (lc_frame == LC_K) {\n            vt_ib = vt_n - 1;\n            memcpy(lc_fm[1]', 1)
a = 'int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {\n#if HARDEN\n    imu = hz_filter(imu, &imu_count);\n#endif\n'
assert a in s
s = s.replace(a, a + '    if (!initialized) vt_hist_reset();\n    if (imu_count > 0) vt_hist_push(frame, imu, imu_count);\n', 1)
open(sys.argv[3], 'w').write(s)
