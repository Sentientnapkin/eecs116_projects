"""mk_r10.py IN.c OUT.c : reconstructed tav.c (mk_tav.py) -> r10.c, the real-rig-gated changes. Every change is compiled
only when its switch is non-zero (-D flag) and acts only when the config's camera-IMU rotation is far from the
stage-3 default (r10_real, set in init), so switches off == tav.c and synthetic episodes run the identical code path.

  R10_NET=1     velocity-net inputs/outputs in a virtual IMU frame B' with the synthetic mount (R_cam_B' = default):
                IMU-frame vectors fed to the net (mean specific force, mean gyro, dv, relative rotation) are rotated by
                M^T and the net's body-frame velocity is read in B' (lc_Rf5 -> lc_Rf5 M), M = R_cam_imu^T R_default.
  R10_VIMU=1    every IMU sample rotated into a virtual frame v with the stage-3 mount (v = Rd^T R_cam_imu imu) and the
                filter given T_cam_v = [Rd | t]: thrust model, net, priors see the synthetic axes (coordinator fix f).
  R10_BG=1      real rig: gyro-bias clamp +-R10_BGMAX (0.06; base +-0.021) and prior sigma R10_BGSD (0.03; base 0.0115).
  R10_GOVB=n    governor budget GOV_B on the real rig (base 3.8e6), to keep the real per-frame fuel peak down.
  R10_NOTHR=1   no thrust-model accel-bias rows on the real rig.
  R10_DUP=1     repeated (dropped) frame: if 30 sampled rows are byte-identical to the previous frame's, skip vision()
                for this step (IMU propagation, priors and the net still run).
  R10_DMS=x     corner threshold DETECT_MIN_SCORE on the real rig (base 100).
  R10_NOISE=1 R10_GNS=s R10_ANS=s   gyro / accel white-noise sigma scale on the real rig (base 0.07 / 0.28 per sample).
"""
import sys

s = open(sys.argv[1]).read()


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old[:80], s.count(old))
    s = s.replace(old, new)


# ---- switches + gate state (top of file, after the fixed #defines) ----
rep("#define PIXEL_STD 0.6\n#define FC_RMAX 0.6\n", """#define PIXEL_STD 0.6\n#define FC_RMAX 0.6\n#ifndef R10_NET
#define R10_NET 0
#endif
#ifndef R10_DUP
#define R10_DUP 0
#endif
#ifndef R10_DMS
#define R10_DMS 0
#endif
#ifndef R10_NOISE
#define R10_NOISE 0
#endif
#ifndef R10_GNS
#define R10_GNS 1.0
#endif
#ifndef R10_ANS
#define R10_ANS 1.0
#endif
#ifndef R10_VIMU
#define R10_VIMU 0
#endif
#ifndef R10_NOTHR
#define R10_NOTHR 0
#endif
#ifndef R10_BG
#define R10_BG 0
#endif
#ifndef R10_GOVB
#define R10_GOVB 0
#endif
#ifndef R10_BGMAX
#define R10_BGMAX 0.06
#endif
#ifndef R10_BGSD
#define R10_BGSD 0.03
#endif
static int r10_real; static double r10_M[9], r10_Rv[9]; /* real rig (camera-IMU mount far from the stage-3 default); M = R_cam_imu^T R_def */
""")

# ---- IMU noise as variables (only with R10_GNS / R10_ANS) ----
rep("#define GYRO_NOISE 0.07        /* rad/s, white noise per 200 Hz sample */\n#define ACCEL_NOISE 0.28       /* m/s^2, white noise per sample */\n",
    """#if R10_NOISE
static double r10_gn = 0.07, r10_an = 0.28;
#define GYRO_NOISE r10_gn
#define ACCEL_NOISE r10_an
#else
#define GYRO_NOISE 0.07        /* rad/s, white noise per 200 Hz sample */
#define ACCEL_NOISE 0.28       /* m/s^2, white noise per sample */
#endif
""")

# ---- governor budget as a variable (only with R10_GOVB) ----
rep("""#ifndef GOV_B
#define GOV_B 3.6e6
#endif
""", """#ifndef GOV_B
#define GOV_B 3.6e6
#endif
#if R10_GOVB
static const double r10_govb_base = GOV_B;
static double r10_govb = GOV_B;
#undef GOV_B
#define GOV_B r10_govb
#endif
""")

# ---- corner threshold as a variable (only with R10_DMS) ----
rep("#ifndef DETECT_MIN_SCORE\n#define DETECT_MIN_SCORE 1000.0\n#endif\n", """#ifndef DETECT_MIN_SCORE
#define DETECT_MIN_SCORE 1000.0
#endif
#if R10_DMS
static double r10_dms = DETECT_MIN_SCORE;
#undef DETECT_MIN_SCORE
#define DETECT_MIN_SCORE r10_dms
#endif
""")

# ---- gate in init ----
rep("""    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) R_bc[3 * i + j] = T_imu_cam[4 * i + j]; p_bc[i] = T_imu_cam[4 * i + 3]; }
    initialized = 0;
""", """    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) R_bc[3 * i + j] = T_imu_cam[4 * i + j]; p_bc[i] = T_imu_cam[4 * i + 3]; }
    initialized = 0;
    { /* r10 gate: stage-3 default R_cam_imu = [[0,-1,0],[0,0,-1],[1,0,0]] (camera z = IMU x); the real rig has camera z = -IMU z */
        static const double Rd[9] = {0, -1, 0, 0, 0, -1, 1, 0, 0};
        double dev = 0;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double d = T_cam_imu[4 * i + j] - Rd[3 * i + j]; dev += d * d; }
        r10_real = dev > 0.5;
#if R10_VIMU
        if (r10_real) { /* virtual IMU frame v with the stage-3 mount: v = Rv imu, Rv = Rd^T R_cam_imu; filter gets T_cam_v = [Rd | t] */
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double a = 0; for (int k = 0; k < 3; k++) a += Rd[3 * k + i] * T_cam_imu[4 * k + j]; r10_Rv[3 * i + j] = a; }
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) T_cam_imu[4 * i + j] = Rd[3 * i + j];
            memset(T_imu_cam, 0, sizeof T_imu_cam);
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) T_imu_cam[4 * i + j] = T_cam_imu[4 * j + i];
                T_imu_cam[4 * i + 3] = -(T_cam_imu[i] * T_cam_imu[3] + T_cam_imu[4 + i] * T_cam_imu[7] + T_cam_imu[8 + i] * T_cam_imu[11]);
            }
            T_imu_cam[15] = 1;
            for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) R_bc[3 * i + j] = T_imu_cam[4 * i + j]; p_bc[i] = T_imu_cam[4 * i + 3]; }
        }
#endif
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double a = 0; for (int k = 0; k < 3; k++) a += T_cam_imu[4 * k + i] * Rd[3 * k + j]; r10_M[3 * i + j] = a; }
#if R10_GOVB
        r10_govb = r10_real ? (double)R10_GOVB : r10_govb_base;
#endif
#if R10_DMS
        r10_dms = r10_real ? (double)R10_DMS : r10_dms_base;
#endif
#if R10_NOISE
        r10_gn = r10_real ? 0.07 * R10_GNS : 0.07; r10_an = r10_real ? 0.28 * R10_ANS : 0.28;
#endif
    }
""")
# base value of the threshold for the reset above
rep("static double r10_dms = DETECT_MIN_SCORE;\n", "static const double r10_dms_base = DETECT_MIN_SCORE;\nstatic double r10_dms = DETECT_MIN_SCORE;\n")

# ---- net inputs in B' ----
rep("""        sn_vec[18] = (float)(fx / 100.0);
    }
    if (sn_step(k)) {""", """        sn_vec[18] = (float)(fx / 100.0);
#if R10_NET
        if (r10_real) /* IMU-frame vectors -> virtual synthetic-mount frame B': v' = M^T v (rotation vector of M^T Rb M = M^T w) */
            for (int g = 0; g < 6; g++) {
                float *v = sn_vec + 3 * g; double a[3] = {v[0], v[1], v[2]}, b[3];
                if (g == 0 || g == 2) { a[0] = lc_fm[g / 2][0] / 9.81; a[1] = lc_fm[g / 2][1] / 9.81; a[2] = lc_fm[g / 2][2] / 9.81; }
                if (g == 1 || g == 3) { a[0] = lc_gm[g / 2][0]; a[1] = lc_gm[g / 2][1]; a[2] = lc_gm[g / 2][2]; }
                m3tvec(r10_M, a, b);
                v[0] = (float)b[0]; v[1] = (float)b[1]; v[2] = (float)b[2];
            }
#endif
    }
    if (sn_step(k)) {""")
rep("""static void lc_apply(void) {
    double sd[3], mu[3], dw[3], r[3];
""", """static void lc_apply(void) {
    double sd[3], mu[3], dw[3], r[3];
#if R10_NET
    double lc_Rf5[9]; /* net velocity is in B' axes: world <- B' = (world <- B) M */
    if (r10_real) m3mul(lc_Rf5_, r10_M, lc_Rf5); else memcpy(lc_Rf5, lc_Rf5_, sizeof lc_Rf5);
#endif
""")
rep("static double lc_Rc[9], lc_Vi[3], lc_Rs[9], lc_Vs[3], lc_R5[9], lc_V5[3], lc_fm[2][3], lc_gm[2][3], lc_tprev, lc_Rf5[9], lc_vf5[3];",
    """static double lc_Rc[9], lc_Vi[3], lc_Rs[9], lc_Vs[3], lc_R5[9], lc_V5[3], lc_fm[2][3], lc_gm[2][3], lc_tprev, lc_Rf5[9], lc_vf5[3];
static double *const lc_Rf5_ = lc_Rf5;""")

# ---- virtual IMU: rotate every sample ----
rep("""int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
#if HARDEN""", """int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
#if R10_VIMU
    static double r10_ib[7 * 256];
    if (r10_real && imu_count > 0 && imu_count <= 256) {
        for (int r = 0; r < imu_count; r++) {
            const double *a = imu + 7 * r; double *b = r10_ib + 7 * r;
            b[0] = a[0];
            for (int i = 0; i < 3; i++) { b[1 + i] = r10_Rv[3 * i] * a[1] + r10_Rv[3 * i + 1] * a[2] + r10_Rv[3 * i + 2] * a[3];
                                          b[4 + i] = r10_Rv[3 * i] * a[4] + r10_Rv[3 * i + 1] * a[5] + r10_Rv[3 * i + 2] * a[6]; }
        }
        imu = r10_ib;
    }
#endif
#if HARDEN""")
rep("if (AB_THRUST && det > 0 && (s11", "if (AB_THRUST && !(R10_NOTHR && r10_real) && det > 0 && (s11")
# ---- gyro-bias clamp and prior on the real rig ----
rep("    for (int i = 0; i < 3; i++) { if (bg[i] > LV_BGMAX) bg[i] = LV_BGMAX; if (bg[i] < -LV_BGMAX) bg[i] = -LV_BGMAX; }",
    """#if R10_BG
    if (r10_real) { for (int i = 0; i < 3; i++) { if (bg[i] > R10_BGMAX) bg[i] = R10_BGMAX; if (bg[i] < -R10_BGMAX) bg[i] = -R10_BGMAX; } } else
#endif
    for (int i = 0; i < 3; i++) { if (bg[i] > LV_BGMAX) bg[i] = LV_BGMAX; if (bg[i] < -LV_BGMAX) bg[i] = -LV_BGMAX; }""")
rep("    set_block(BG, BG, I3, INV_BGSD > 0 ? INV_BGSD * INV_BGSD : GYRO_BIAS_MAX * GYRO_BIAS_MAX / 3);",
    """#if R10_BG
    if (r10_real) set_block(BG, BG, I3, R10_BGSD * R10_BGSD); else
#endif
    set_block(BG, BG, I3, INV_BGSD > 0 ? INV_BGSD * INV_BGSD : GYRO_BIAS_MAX * GYRO_BIAS_MAX / 3);""")
# ---- repeated-frame skip ----
rep("""    tc_rows = 0;
    vision(frame);
""", """    tc_rows = 0;
#if R10_DUP
    if (!(r10_real && r10_isdup(frame, 0)))
#endif
    vision(frame);
""")
rep("""        cur_pyr = 0;
        build_pyramid(frame, cur_pyr);
""", """        cur_pyr = 0;
#if R10_DUP
        if (r10_real) r10_isdup(frame, 1);
#endif
        build_pyramid(frame, cur_pyr);
""")
rep("int32_t init(const char *json, uint32_t length) {", """#if R10_DUP
/* 30 sampled rows (every 8th) of the RGB frame vs the previous frame's: identical -> repeated frame. reset=1 stores only. */
static uint8_t r10_rows[30][960];
static int r10_isdup(const uint8_t *frame, int reset) {
    int same = !reset;
    for (int k = 0; k < 30; k++) {
        const uint8_t *p = frame + 960 * (8 * k + 3);
        if (same) {
            v128_t acc = wasm_i8x16_splat(0);
            for (int j = 0; j < 960; j += 16) acc = wasm_v128_or(acc, wasm_v128_xor(wasm_v128_load(p + j), wasm_v128_load(r10_rows[k] + j)));
            if (wasm_v128_any_true(acc)) same = 0;
        }
        if (!same) memcpy(r10_rows[k], p, 960);
    }
    return same;
}
#endif
int32_t init(const char *json, uint32_t length) {""")
open(sys.argv[2], "w").write(s)
