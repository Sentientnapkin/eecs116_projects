/* r9.c: second diagnostic probe for the real-world viobench episodes (length-agnostic). Scores badly on purpose.
 * Layout and decoding: RUN.md and decode_r9.py. Every frame k >= 1 does the same data-independent work (select-only
 * code, fixed loop counts); frame 0 also parses the config with strtod (never reported).
 *
 * Channels (statistics windows in frames)
 *   fuel_init             2^20 + 2*XI                 XI 29 b: fx, fy, cfg_ok (config echo / check)
 *   velocity_rmse         frame 480 v=(V,0,0)         QVEL 42 b: time offset, rolling shutter, SEs (20..470)
 *   angular_velocity_rmse frame 480 w=(V,0,0)         QANG 42 b: gyro scale / misalignment, radial k1 (20..470)
 *   ate + rpe_translation y = A on 471..510, z = C on 491..510 (A, C in [2^62, 2^63)): two equations, 42 b each
 *                         A: IMU spectrum (20..470)   C: scene (20..470)
 *   final_drift           x = F_k every frame (F < 2^32): whole-episode stats, 21 b
 *   fuel median           staircase (r8): IMU periodicity / smoothness, frames 0..(100j-47)
 *   fuel p95 / p99 / max  G2 409..504, G3 505..529, G4 530 (r8): gravity / start gyro (0..19), image softness (20..408)
 *   orientation           raw gyro integration -> rotation_rmse/max, rpe_rotation = gyro dead-reckoning error vs GT.
 */
#include "viobench_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef DEBUGX
#include <stdio.h>
#endif

#define IW 320
#define IH 240
#define NPX (IW * IH)
#define W2 160
#define H2 120
#define TW 40
#define TH 30
#define NT 16
#define NIT 4
#define NP 17

#define G2A 409
#define G3A 505
#define G4F 530
#define LATCH_E 408
#define LATCH_M 470
#define VEL_F 480
#define PA0 471
#define PA1 511
#define PC0 491
#define PC1 511
#define WIN0 20
#define W_ST 100
#define OFF_ST 46
#define J_MAX 30
#define S_ST (1ull << 17)
#define B2 (1ull << 22)
#define B3 (1ull << 25)
#define B4 (1ull << 27)
#define BI (1ull << 20)
#define MAXC 2048

/* ---------------------------------------------------------------- branch-free helpers */
static inline uint64_t usel(int c, uint64_t a, uint64_t b) { return b ^ ((a ^ b) & (0 - (uint64_t)(c != 0))); }
static inline double dsel(int c, double a, double b) {
    union { double d; uint64_t u; } x = {a}, y = {b}, r;
    r.u = usel(c, x.u, y.u);
    return r.d;
}
static inline int64_t isel(int c, int64_t a, int64_t b) { return (int64_t)usel(c, (uint64_t)a, (uint64_t)b); }
static inline double dmin(double a, double b) { return dsel(a < b, a, b); }
static inline double dmax(double a, double b) { return dsel(a > b, a, b); }
static inline double dclamp(double x, double lo, double hi) { return dmin(dmax(x, lo), hi); }

__attribute__((noinline)) static void burn(uint64_t n) {
    volatile uint64_t c = n;
    while (c) c = c - 1;
}

static double flog2(double x) { /* x > 0 */
    union { double d; uint64_t u; } v = {x};
    const int64_t e = (int64_t)((v.u >> 52) & 0x7ff) - 1023;
    v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
    const double s = (v.d - 1.0) / (v.d + 1.0), s2 = s * s;
    const double ln = 2.0 * s * (1.0 + s2 * (1.0 / 3 + s2 * (1.0 / 5 + s2 * (1.0 / 7 + s2 * (1.0 / 9 + s2 / 11)))));
    return (double)e + ln * 1.4426950408889634;
}

/* x in [lo, hi] -> 0..levels-1 (rounded, clamped; NaN -> 0) */
static uint32_t qlin(double x, double lo, double hi, uint32_t levels) {
    double t = (x - lo) / (hi - lo) * (double)(levels - 1) + 0.5;
    t = dsel(t > 0, t, 0.0);
    const double top = (double)(levels - 1);
    t = dsel(t < top, t, top);
    return (uint32_t)t;
}
static uint32_t qlog(double x, double lo2, double hi2, uint32_t levels) {
    x = dsel(x > 1e-30, x, 1e-30);
    x = dsel(x < 1e30, x, 1e30);
    return qlin(flog2(x), lo2, hi2, levels);
}
static uint32_t lev2(double x, double a, double b, double c) { return (uint32_t)(x >= a) + (uint32_t)(x >= b) + (uint32_t)(x >= c); }
static uint64_t chkn(uint64_t p, int nib) {
    uint64_t s = 0;
    for (int i = 0; i < nib; i++) s += (p >> (4 * i)) & 15;
    return s % 15;
}
/* metric values (exact doubles) */
static double mval(uint64_t p) { return 64.0 * (double)((1ull << 20) + (chkn(p, 11) << 42 | p)); }      /* < 2^52 */
static double bigval(uint64_t p) { return 65536.0 * (double)((1ull << 46) + (chkn(p, 11) << 42 | p)); } /* [2^62,2^63) */
static double fval(uint64_t p) { return 64.0 * (double)((1ull << 25) + (chkn(p, 6) << 21 | p)); }       /* [2^31,2^32) */

/* ---------------------------------------------------------------- memory: fixed-cost bump allocator */
#define ARENA (1u << 22)
static uint8_t arena[ARENA] __attribute__((aligned(16)));
static uint32_t arena_off;

/* ---------------------------------------------------------------- config (as r8) */
static char cfgbuf[MAXC + 16];
static double pv[32];
static int64_t npv;
static double fx = 200, fy = 200, cx = 160, cy = 120, Rci[9] = {0, -1, 0, 0, 0, -1, 1, 0, 0}, tci[3];
static double qci[4] = {1, 0, 0, 0}; /* w, x, y, z of R_cam_imu */
static uint32_t XI;
static int cfg_ok_i;

static const double P10[64] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e24, 1e25, 1e26, 1e27, 1e28, 1e29, 1e30, 1e31, 1e32, 1e33, 1e34,
    1e35, 1e36, 1e37, 1e38, 1e39, 1e40, 1e41, 1e42, 1e43, 1e44, 1e45, 1e46, 1e47, 1e48, 1e49, 1e50, 1e51, 1e52, 1e53,
    1e54, 1e55, 1e56, 1e57, 1e58, 1e59, 1e60, 1e61, 1e62, 1e63};

static void cparse(void) {
    int64_t in = 0, inexp = 0, exneg = 0, neg = 0, dot = 0, nd = 0, frac = 0, drop = 0, ex = 0, idx = 0;
    uint64_t mant = 0;
    for (int i = 0; i < 32; i++) pv[i] = 0;
    for (int i = 0; i < MAXC; i++) {
        const int64_t c = (unsigned char)cfgbuf[i];
        const int64_t d = c - '0';
        const int64_t isd = (uint64_t)d < 10u;
        const int64_t isdot = c == '.', ism = c == '-', isp = c == '+', ise = (c == 'e') | (c == 'E');
        const int64_t cont = in & (isd | isdot | ise | ism | isp);
        const int64_t start = (in ^ 1) & (isd | ism);
        const int64_t end = in & (cont ^ 1);
        const int64_t E = isel(exneg, -ex, ex) - frac + drop;
        int64_t ae = isel(E < 0, -E, E);
        ae = isel(ae > 63, 63, ae);
        const double m = (double)mant;
        double v = dsel(E < 0, m / P10[ae], m * P10[ae]);
        v = dsel(neg, -v, v);
        const int64_t ic = isel(idx < 31, idx, 31);
        pv[ic] = dsel(end, v, pv[ic]);
        idx += end;
        mant = usel(start, 0, mant);
        nd = isel(start, 0, nd); frac = isel(start, 0, frac); drop = isel(start, 0, drop); dot = isel(start, 0, dot);
        inexp = isel(start, 0, inexp); ex = isel(start, 0, ex); exneg = isel(start, 0, exneg);
        neg = isel(start, ism, neg);
        const int64_t now = cont | start;
        const int64_t dig = now & isd & (inexp ^ 1);
        const int64_t take = dig & (nd < 19);
        mant = usel(take, mant * 10u + (uint64_t)(d & 15), mant);
        nd += take & (mant != 0);
        frac += take & dot;
        drop += dig & (take ^ 1) & (dot ^ 1);
        dot |= now & isdot;
        const int64_t ee = now & ise;
        exneg = isel(now & inexp & ism, 1, exneg);
        inexp |= ee;
        const int64_t ed = now & inexp & isd & (ee ^ 1);
        ex = isel(ed & (ex < 1000), ex * 10 + (d & 15), ex);
        in = now;
    }
    npv = idx;
}

static const char *after_key(const char *key) {
    const char *p = strstr(cfgbuf, key);
    if (!p) return 0;
    p += strlen(key);
    while (*p && !(*p == '-' || *p == '+' || *p == '.' || (*p >= '0' && *p <= '9'))) p++;
    return *p ? p : 0;
}
static int json_number(const char *key, double *out) {
    const char *p = after_key(key);
    if (!p) return 0;
    *out = strtod(p, 0);
    return 1;
}
static int json_matrix(const char *key, double out[16]) {
    const char *p = after_key(key);
    for (int i = 0; i < 16; i++) {
        while (p && *p && !(*p == '-' || *p == '+' || *p == '.' || (*p >= '0' && *p <= '9'))) p++;
        if (!p || !*p) return 0;
        char *end;
        out[i] = strtod(p, &end);
        p = end;
    }
    return 1;
}

/* ---------------------------------------------------------------- ABI */
int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }

void *alloc(uint32_t size) {
    const uint32_t s = (size + 15u) & ~15u, o = arena_off;
    const int ok = (uint64_t)o + s <= ARENA;
    arena_off = (uint32_t)usel(ok, o + s, o);
    return (void *)(uintptr_t)usel(ok, (uint64_t)(uintptr_t)(arena + o), 0);
}

int32_t frame_width(void) { return IW; }

int32_t init(const char *json, uint32_t length) {
    const int64_t L = length;
    const int64_t Lm = isel(L > 0, L - 1, 0);
    for (int64_t i = 0; i < MAXC; i++) {
        const int64_t j = isel(i < Lm, i, Lm);
        const int64_t c = (unsigned char)json[j];
        cfgbuf[i] = (char)isel((i < L) & (L > 0), c, 0);
    }
    cfgbuf[MAXC] = 0;
    cparse();
    const double *T = pv + 6;
    double orth = 0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            const double d = T[4 * i] * T[4 * j] + T[4 * i + 1] * T[4 * j + 1] + T[4 * i + 2] * T[4 * j + 2] - (double)(i == j);
            orth = dmax(orth, fabs(d));
        }
    const double det = T[0] * (T[5] * T[10] - T[6] * T[9]) - T[1] * (T[4] * T[10] - T[6] * T[8]) + T[2] * (T[4] * T[9] - T[5] * T[8]);
    cfg_ok_i = (npv == 22) & (pv[0] == 320.0) & (pv[1] == 240.0) & (T[12] == 0.0) & (T[13] == 0.0) & (T[14] == 0.0) &
               (T[15] == 1.0) & (orth < 1e-6) & (det > 0);
    XI = qlin(pv[2], 0.0, 16383 * 0.025, 16384) | qlin(pv[3], 0.0, 16383 * 0.025, 16384) << 14 | (uint32_t)cfg_ok_i << 28;
    burn(BI + 2ull * XI);
    return VIOBENCH_STATUS_OK;
}

/* ---------------------------------------------------------------- state */
static int64_t k;
static uint16_t Yf[NPX];                       /* full-res luma R+2G+B */
static float Ycur[H2][W2], Yprv[H2][W2];       /* 160x120 luma, 0..255 */
static float GX[H2][W2], GY[H2][W2], MX[H2][W2], MY[H2][W2], MK[H2][W2];
static float SXX[H2][W2], SYY[H2][W2], SXY[H2][W2];
static uint64_t sig_prev[4];
static int dup_prev;
/* IMU */
static double prevrow[7];
static double qimu[4] = {1, 0, 0, 0};          /* IMU orientation relative to frame 0 (raw gyro integration) */
static double gtail[3][3];                      /* gyro of the last 3 rows of the previous frame (IMU axes) */
static double what_prev[3];                     /* centred 5-sample gyro mean at t_{k-2} (camera axes) */
static double s_gm[3], s_am[3];
static double ring[6][32];                      /* prefix sums for the Haar bands */
static double psum[6];
static double hb[2][4];                         /* Haar band energies (gyro, accel), L = 1, 2, 4, 8 */
static double hbn;
static double xh1[6], xh2[6];                   /* last two samples per axis (second differences) */
static double eph[2][16];                       /* second-difference energy by sample phase mod 16 */
static double l1g, l2g;                         /* lag-1 / lag-2 second-difference energy (gyro) */
static int64_t imu_bad;
/* regression (per tile): sums over valid frames */
typedef struct {
    double tn[NT], tzu[NT][NP], tzv[NT][NP], tru[NT], trv[NT], tzz[NT][NP * (NP + 1) / 2], tzr[NT][NP], trr[NT];
} Acc;
static Acc AC, AE;                                  /* AC: 2-D tile flow, per-tile intercepts; AE: epipolar-projected */
static double vhat[3] = {0, 0, 1};                  /* translation direction estimate (camera axes) */
#ifndef ENC_EPI
#define ENC_EPI 1                                   /* encode the epipolar-projected (parallax-immune) fits */
#endif
/* the observation of pair (k-1, k) waits one frame: its time-offset regressors need the gyro after t_k */
static double pend_Z[NT][2][NP], pend_J[NT][2][3], pend_rd[NT][2], pend_w[NT], pend_yf[NT], pend_xy[NT][2];
#ifndef FRW
#define FRW 1                                       /* frame-level robust weights (residual vs the running fit) */
#endif
static double frs, frn;
static double fit_p[8][NP], fit_se[8][NP], fit_sig[8];    /* [epi*4 + common*2 + irls] */                             /* running mean of the frame residual */
#ifndef REGV
#define REGV 1                                      /* encoded fit: 0 = plain least squares, 1 = per-tile IRLS */
#endif
static double bandd2[4], bandn[4], lkres, lkresn, nvalid, nobs, rot2, rotn, photo2;
/* scene */
static double ncorner, nocc, eh[4], tex, nscene;
/* softness (window 20..408) */
static double e1x[8], e1y[8], ems[4], ec1, ec2, nsoft;
static uint64_t ncolor;
/* whole episode */
static uint64_t ndup, sYall;
static int64_t run, maxrun, lastend = -1, mingap = 1 << 30, nruns;
/* payloads */
static uint64_t P_lat, X2, X3, X4, QVEL, QANG, QA, QC;
static int gray0;
#ifdef DEBUGX
#endif

static const double COS16[16] = {1, 0.9238795325112867, 0.7071067811865476, 0.3826834323650898, 0, -0.3826834323650898,
    -0.7071067811865476, -0.9238795325112867, -1, -0.9238795325112867, -0.7071067811865476, -0.3826834323650898, 0,
    0.3826834323650898, 0.7071067811865476, 0.9238795325112867};

/* ---------------------------------------------------------------- small math */
static void qmul(const double a[4], const double b[4], double o[4]) {
    const double w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    const double x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    const double y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    const double z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
    o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
/* exp of a small rotation vector (polynomial, |v| < 0.3) */
static void qexp(const double v[3], double o[4]) {
    const double h2 = 0.25 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const double c = 1 - h2 / 2 + h2 * h2 / 24 - h2 * h2 * h2 / 720;
    const double s = 0.5 * (1 - h2 / 6 + h2 * h2 / 120 - h2 * h2 * h2 / 5040);
    o[0] = c; o[1] = s * v[0]; o[2] = s * v[1]; o[3] = s * v[2];
}
static void q2R(const double q[4], double R[9]) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
    R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
    R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
}
static void mv3(const double R[9], const double v[3], double o[3]) {
    o[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
    o[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
    o[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

/* fixed-cost Gauss-Jordan inverse of an SPD matrix (no pivoting; ridge added by the caller) */
static void inv_spd(double A[NP][NP], double Ai[NP][NP], const int n) {
    double M[NP][2 * NP];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) { M[i][j] = A[i][j]; M[i][n + j] = (double)(i == j); }
    for (int c = 0; c < n; c++) {
        const double p = M[c][c];
        const double ip = 1.0 / dsel(fabs(p) > 1e-300, p, 1e-300);
        for (int j = 0; j < 2 * n; j++) M[c][j] *= ip;
        for (int r = 0; r < n; r++) {
            const double f = dsel(r != c, M[r][c], 0.0);
            for (int j = 0; j < 2 * n; j++) M[r][j] -= f * M[c][j];
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) Ai[i][j] = M[i][n + j];
}

/* ---------------------------------------------------------------- frame 0: config (variable cost is fine here) */
static void frame0_config(void) {
    double T[16], w = 0, h = 0;
    int ok = json_matrix("\"T_cam_imu\"", T) & json_number("\"fx\"", &fx) & json_number("\"fy\"", &fy) &
             json_number("\"cx\"", &cx) & json_number("\"cy\"", &cy) & json_number("\"width\"", &w) &
             json_number("\"height\"", &h);
    if (!ok) {
        for (int i = 0; i < 16; i++) T[i] = pv[6 + i];
        fx = pv[2]; fy = pv[3]; cx = pv[4]; cy = pv[5];
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) Rci[3 * i + j] = T[4 * i + j];
        tci[i] = T[4 * i + 3];
    }
    const double *R = Rci;
    double qw, qx, qy, qz;
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0) {
        const double s = sqrt(tr + 1.0) * 2;
        qw = 0.25 * s; qx = (R[7] - R[5]) / s; qy = (R[2] - R[6]) / s; qz = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = sqrt(1.0 + R[0] - R[4] - R[8]) * 2;
        qw = (R[7] - R[5]) / s; qx = 0.25 * s; qy = (R[1] + R[3]) / s; qz = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = sqrt(1.0 + R[4] - R[0] - R[8]) * 2;
        qw = (R[2] - R[6]) / s; qx = (R[1] + R[3]) / s; qy = 0.25 * s; qz = (R[5] + R[7]) / s;
    } else {
        const double s = sqrt(1.0 + R[8] - R[0] - R[4]) * 2;
        qw = (R[3] - R[1]) / s; qx = (R[2] + R[6]) / s; qy = (R[5] + R[7]) / s; qz = 0.25 * s;
    }
    const double n = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    qci[0] = qw / n; qci[1] = qx / n; qci[2] = qy / n; qci[3] = qz / n;
#ifdef DEBUGX
    fprintf(stderr, "PROBECFG fx=%.9g fy=%.9g cx=%.9g cy=%.9g t=%.6g,%.6g,%.6g cfg_ok=%d npv=%lld\n", fx, fy, cx, cy, tci[0],
            tci[1], tci[2], cfg_ok_i, (long long)npv);
#endif
}

/* ---------------------------------------------------------------- per-frame image pass (full res) */
static void image_pass(const uint8_t *f, uint64_t sig[4], uint64_t *colpx, uint64_t *ysum, double ws) {
    uint64_t r = 0, g = 0, b = 0, hsh = 0, col = 0;
    uint64_t a1x[8] = {0}, a1y[8] = {0}, ams[4] = {0}, c1 = 0, c2 = 0;
    for (int y = 0; y < IH; y++) {
        const uint8_t *row = f + (size_t)y * IW * 3;
        uint16_t *yr = Yf + y * IW;
        uint32_t rr = 0, gg = 0, bb = 0, ws_ = 0, cl = 0;
        for (int x = 0; x < IW; x++) {
            const uint32_t R = row[3 * x], G = row[3 * x + 1], B = row[3 * x + 2];
            rr += R; gg += G; bb += B;
            cl += (R != G) | (G != B);
            ws_ += (uint32_t)(x + 1) * (R + 3 * G + 5 * B);
            yr[x] = (uint16_t)(R + 2 * G + B);
        }
        /* chroma (R-G, B-G) lag-1 / lag-2 horizontal energy */
        uint64_t q1 = 0, q2 = 0;
        for (int x = 0; x < IW - 2; x++) {
            const int u0 = (int)row[3 * x] - (int)row[3 * x + 1], v0 = (int)row[3 * x + 2] - (int)row[3 * x + 1];
            const int u1 = (int)row[3 * x + 3] - (int)row[3 * x + 4], v1 = (int)row[3 * x + 5] - (int)row[3 * x + 4];
            const int u2 = (int)row[3 * x + 6] - (int)row[3 * x + 7], v2 = (int)row[3 * x + 8] - (int)row[3 * x + 7];
            q1 += (uint64_t)((u1 - u0) * (u1 - u0) + (v1 - v0) * (v1 - v0));
            q2 += (uint64_t)((u2 - u0) * (u2 - u0) + (v2 - v0) * (v2 - v0));
        }
        c1 += q1; c2 += q2;
        r += rr; g += gg; b += bb; col += cl;
        hsh += (uint64_t)(y + 1) * ws_;
    }
    /* luma: phase-resolved first differences (8x8 blocks, 2x upscaling) and multi-scale energies */
    for (int y = 0; y < IH; y++) {
        const uint16_t *yr = Yf + y * IW;
        for (int x = 0; x < IW - 8; x++) {
            const int d1 = (int)yr[x + 1] - (int)yr[x];
            const int d2 = (int)yr[x + 2] - (int)yr[x];
            const int d4 = (int)yr[x + 4] - (int)yr[x];
            const int d8 = (int)yr[x + 8] - (int)yr[x];
            a1x[x & 7] += (uint64_t)(d1 * d1);
            ams[0] += (uint64_t)(d1 * d1); ams[1] += (uint64_t)(d2 * d2); ams[2] += (uint64_t)(d4 * d4); ams[3] += (uint64_t)(d8 * d8);
        }
    }
    for (int y = 0; y < IH - 1; y++) {
        const uint16_t *y0 = Yf + y * IW, *y1 = y0 + IW;
        uint64_t s = 0;
        for (int x = 0; x < IW; x++) {
            const int d = (int)y1[x] - (int)y0[x];
            s += (uint64_t)(d * d);
        }
        a1y[y & 7] += s;
    }
    for (int i = 0; i < 8; i++) { e1x[i] += ws * (double)a1x[i]; e1y[i] += ws * (double)a1y[i]; }
    for (int i = 0; i < 4; i++) ems[i] += ws * (double)ams[i];
    ec1 += ws * (double)c1; ec2 += ws * (double)c2;
    nsoft += ws;
    sig[0] = r; sig[1] = g; sig[2] = b; sig[3] = hsh;
    *colpx = col;
    *ysum = r + 2 * g + b;
}

/* 160x120 luma, template gradients and structure tensor of the previous frame */
static void downsample(void) {
    for (int v = 0; v < H2; v++)
        for (int u = 0; u < W2; u++) {
            const uint16_t *p = Yf + (2 * v) * IW + 2 * u;
            Ycur[v][u] = (float)(p[0] + p[1] + p[IW] + p[IW + 1]) * (1.0f / 16.0f);
        }
}

static void template_grad(double wsc, double *cornfrac, double *occfrac, double ehist[4], double *texm) {
    for (int v = 0; v < H2; v++)
        for (int u = 0; u < W2; u++) {
            const int ul = u - (u > 0), ur = u + (u < W2 - 1), vu = v - (v > 0), vd = v + (v < H2 - 1);
            const float gx = 0.5f * (Yprv[v][ur] - Yprv[v][ul]);
            const float gy = 0.5f * (Yprv[vd][u] - Yprv[vu][u]);
            const float in = (float)((u > 0) & (u < W2 - 1) & (v > 0) & (v < H2 - 1));
            GX[v][u] = gx * in; GY[v][u] = gy * in;
        }
    /* structure tensor, 3x3 box (separable), min eigenvalue -> corner pixels; edge orientation histogram */
    for (int v = 0; v < H2; v++)
        for (int u = 1; u < W2 - 1; u++) {
            double a = 0, b = 0, c = 0;
            for (int d = -1; d <= 1; d++) {
                const double gx = GX[v][u + d], gy = GY[v][u + d];
                a += gx * gx; b += gx * gy; c += gy * gy;
            }
            SXX[v][u] = (float)a; SXY[v][u] = (float)b; SYY[v][u] = (float)c;
        }
    uint32_t occ[8][10];
    memset(occ, 0, sizeof occ);
    double nc = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0, tx = 0;
    for (int v = 1; v < H2 - 1; v++)
        for (int u = 1; u < W2 - 1; u++) {
            const double a = SXX[v - 1][u] + SXX[v][u] + SXX[v + 1][u];
            const double b = SXY[v - 1][u] + SXY[v][u] + SXY[v + 1][u];
            const double c = SYY[v - 1][u] + SYY[v][u] + SYY[v + 1][u];
            const double lmin = 0.5 * (a + c) - sqrt(0.25 * (a - c) * (a - c) + b * b);
            const uint32_t isc = lmin > 9.0 * 16.0;   /* both gradient directions above ~4 gray levels / px (160 res) */
            nc += isc;
            occ[v >> 4][u >> 4] |= isc;
            const double gx = GX[v][u], gy = GY[v][u], g2 = gx * gx + gy * gy;
            const double ax = fabs(gx), ay = fabs(gy);
            const double w = dsel(g2 > 16.0, g2, 0.0);
            const int hor = ax > 2.414 * ay, ver = ay > 2.414 * ax, pos = gx * gy > 0;
            e0 += w * hor; e2 += w * ver;
            e1 += w * ((hor | ver) ^ 1) * pos; e3 += w * ((hor | ver) ^ 1) * (pos ^ 1);
            tx += g2;
        }
    double oc = 0;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 10; j++) oc += occ[i][j] & 1;
    (void)wsc;
    *cornfrac = nc;
    *occfrac = oc / 80.0;
    ehist[0] = e0; ehist[1] = e1; ehist[2] = e2; ehist[3] = e3;
    *texm = tx / ((W2 - 2) * (H2 - 2));
}

/* ---------------------------------------------------------------- payloads */
static uint64_t pay_fd(double n) {
    const double Y = (double)sYall / (4.0 * n * NPX);
    const uint32_t dq = (uint32_t)(ndup < 127 ? ndup : 127);
    const uint32_t bq = (uint32_t)isel(maxrun > 7, 7, maxrun);
    const uint32_t gq = (uint32_t)(nruns >= 2) * (1u + qlin(flog2((double)mingap + (mingap == 0)), 0.0, 10.5, 15));
    return (uint64_t)dq | (uint64_t)bq << 7 | (uint64_t)gq << 10 | (uint64_t)qlin(Y, 0, 254, 128) << 14;
}
static double harm(const double e[16], int h, double *tot) {
    double re = 0, im = 0, s = 0;
    for (int i = 0; i < 16; i++) {
        re += e[i] * COS16[(h * i) & 15];
        im += e[i] * COS16[(h * i + 12) & 15]; /* sin = cos(x - pi/2) */
        s += e[i];
    }
    *tot = s;
    return sqrt(re * re + im * im) / (s + 1e-300);
}
static uint64_t pay_med(void) {
    uint64_t x = 0;
    double t;
    for (int s = 0; s < 2; s++) {
        const int hs[3] = {8, 5, 4};
        for (int i = 0; i < 3; i++)
            x |= (uint64_t)lev2(harm(eph[s], hs[i], &t), 0.05, 0.15, 0.4) << (2 * (3 * s + i));
    }
    return x | (uint64_t)qlin(l1g / (l2g + 1e-300), 0, 1.4, 8) << 12;
}
/* gravity (frames 0..19) + softness (20..408) */
static uint64_t pay_x2(int gray) {
    const double ax = s_am[0] / 20, ay = s_am[1] / 20, az = s_am[2] / 20;
    const double nrm = sqrt(ax * ax + ay * ay + az * az) + 1e-12;
    double o = 0;
    for (int i = 0; i < 7; i++) o += e1x[i];
    const double blkx = e1x[7] / (o / 7 + 1e-300);
    return (uint64_t)qlin(ay / nrm, -1, 1, 256) | (uint64_t)qlin(az / nrm, -1, 1, 256) << 8 | (uint64_t)(ax > 0) << 16 |
           (uint64_t)qlog(blkx, -0.5, 3.25, 16) << 17 | (uint64_t)(gray != 0) << 21;
}
static uint64_t pay_x3(void) {
    uint64_t x = 0;
    for (int a = 0; a < 3; a++) x |= (uint64_t)qlin(s_gm[a] / 20, -0.635, 0.635, 128) << (7 * a);
    return x | (uint64_t)qlin(ems[1] / (ems[2] + 1e-300), 0.2, 0.9, 8) << 21;
}
static uint64_t pay_x4(void) {
    double o = 0, ev = 0, od = 0, evy = 0, ody = 0;
    for (int i = 0; i < 7; i++) o += e1y[i];
    for (int i = 0; i < 8; i += 2) { ev += e1x[i]; od += e1x[i + 1]; evy += e1y[i]; ody += e1y[i + 1]; }
    const double blky = e1y[7] / (o / 7 + 1e-300);
    return 0xAull | (uint64_t)qlog(blky, -0.5, 3.25, 16) << 4 | (uint64_t)qlin(flog2((ev + 1e-300) / (od + 1e-300)), -2, 1.75, 16) << 8 |
           (uint64_t)qlin(flog2((evy + 1e-300) / (ody + 1e-300)), -2, 1.75, 16) << 12 |
           (uint64_t)qlin(ems[0] / (ems[1] + 1e-300), 0.2, 0.95, 16) << 16 | (uint64_t)qlin(ems[2] / (ems[3] + 1e-300), 0.2, 0.9, 8) << 20 |
           (uint64_t)qlin(ec1 / (ec2 + 1e-300), 0.2, 0.95, 16) << 23;
}
/* IMU spectrum: Haar band energies (per sample, summed over 3 axes) */
static uint64_t pay_A(void) {
    uint64_t x = 0;
    const double n = hbn + (hbn == 0);
    for (int s = 0; s < 2; s++)
        for (int b = 0; b < 4; b++) x |= (uint64_t)qlog(hb[s][b] / n, s ? -28.0 : -34.0, s ? 3.0 : -3.0, 32) << (5 * (4 * s + b));
    return x | (uint64_t)(imu_bad == 0) << 40 | (uint64_t)(gray0 != 0) << 41;
}

/* ---------------------------------------------------------------- regression solve -> QVEL, QANG */
static void acc_add(Acc *a, int t, double w, double Z[2][NP], const double rd[2]) {
    a->tn[t] += w;
    a->tru[t] += w * rd[0]; a->trv[t] += w * rd[1];
    a->trr[t] += w * (rd[0] * rd[0] + rd[1] * rd[1]);
    int p = 0;
    for (int i = 0; i < NP; i++) {
        a->tzu[t][i] += w * Z[0][i]; a->tzv[t][i] += w * Z[1][i];
        a->tzr[t][i] += w * (Z[0][i] * rd[0] + Z[1][i] * rd[1]);
        for (int j = i; j < NP; j++, p++) a->tzz[t][p] += w * (Z[0][i] * Z[0][j] + Z[1][i] * Z[1][j]);
    }
}
/* per-tile centred normal equations (intercept per tile and component) */
static double TA[NT][NP][NP], Tb[NT][NP], Tc[NT], Tn[NT];
static void tile_normals(const Acc *a, const int center) {
    for (int t = 0; t < NT; t++) {
        const double n = a->tn[t], in = (double)center / (n + (n == 0));
        int q = 0;
        for (int i = 0; i < NP; i++)
            for (int j = i; j < NP; j++, q++) {
                const double v = a->tzz[t][q] - (a->tzu[t][i] * a->tzu[t][j] + a->tzv[t][i] * a->tzv[t][j]) * in;
                TA[t][i][j] = v; TA[t][j][i] = v;
            }
        for (int i = 0; i < NP; i++) Tb[t][i] = a->tzr[t][i] - (a->tzu[t][i] * a->tru[t] + a->tzv[t][i] * a->trv[t]) * in;
        Tc[t] = a->trr[t] - (a->tru[t] * a->tru[t] + a->trv[t] * a->trv[t]) * in;
        Tn[t] = n;
    }
}
/* map NP parameters to the fitted set: common-tau model sums the three tau columns (n = NP - 2) */
static inline int pmap(int i, int common, int epi) {
    if (!epi && i >= 14) return -1;                 /* gyro-bias columns: epipolar model only (the 2-D model has intercepts) */
    return common ? (i < 9 ? i : (i < 12 ? 9 : i - 2)) : i;
}
/* weighted least squares over tiles; IRLS (tile weight = 1 / tile residual variance) when irls != 0.
   Returns the NP-length parameter vector (common: tau copied to 9..11) and standard errors. */
static void fit(int common, int irls, int epi, double p[NP], double se[NP], double *sig) {
    const int n = (epi ? NP : NP - 3) - (common ? 2 : 0);
    double w[NT], A[NP][NP], Ai[NP][NP], b[NP], q[NP];
    for (int t = 0; t < NT; t++) w[t] = 1.0;
    double s2 = 0;
    for (int it = 0; it < 3; it++) {
        for (int i = 0; i < NP; i++) { b[i] = 0; for (int j = 0; j < NP; j++) A[i][j] = 0; }
        for (int t = 0; t < NT; t++)
            for (int i = 0; i < NP; i++) {
                const int a = pmap(i, common, epi);
                if (a < 0) continue;                         /* depends on the variant only: same work every frame */
                b[a] += w[t] * Tb[t][i];
                for (int j = 0; j < NP; j++) {
                    const int c = pmap(j, common, epi);
                    if (c < 0) continue;
                    A[a][c] += w[t] * TA[t][i][j];
                }
            }
        double tr = 0;
        for (int i = 0; i < n; i++) tr += A[i][i];
        for (int i = 0; i < n; i++) A[i][i] += 1e-9 * tr / n + 1e-12;
        inv_spd(A, Ai, n);
        for (int i = 0; i < n; i++) { q[i] = 0; for (int j = 0; j < n; j++) q[i] += Ai[i][j] * b[j]; }
        for (int i = 0; i < NP; i++) { const int a = pmap(i, common, epi); p[i] = a < 0 ? 0.0 : q[a < 0 ? 0 : a]; }
        double rs[NT], sr = 0, sw = 0, wr = 0, dof = 0;
        for (int t = 0; t < NT; t++) {
            double pAp = 0, pb = 0;
            for (int i = 0; i < NP; i++) {
                pb += p[i] * Tb[t][i];
                double r = 0;
                for (int j = 0; j < NP; j++) r += TA[t][i][j] * p[j];
                pAp += p[i] * r;
            }
            const double res = dmax(Tc[t] - 2 * pb + pAp, 0.0);
            const double d = epi ? Tn[t] : dmax(2 * Tn[t] - 2, 0.0);
            rs[t] = res / (d + (d == 0));
            sr += rs[t] * (Tn[t] > 0); sw += (double)(Tn[t] > 0);
            wr += w[t] * res; dof += d;
        }
        s2 = wr / dmax(dof - n, 1.0);
        const double fl = 0.1 * sr / (sw + (sw == 0)) + 1e-12;
        for (int t = 0; t < NT; t++) w[t] = dsel(irls != 0, 1.0 / (rs[t] + fl), 1.0);
    }
    for (int i = 0; i < NP; i++) {
        const int a = pmap(i, common, epi), aa = a < 0 ? 0 : a;
        se[i] = a < 0 ? 0.0 : sqrt(dmax(s2 * Ai[aa][aa], 0.0));
    }
    *sig = sqrt(s2);
}
static void solve_reg(uint64_t *qv, uint64_t *qa, uint64_t *qcs) {
    tile_normals(&AC, 1);
    for (int v = 0; v < 4; v++) fit(v >> 1, v & 1, 0, fit_p[v], fit_se[v], &fit_sig[v]);
    tile_normals(&AE, 0);
    for (int v = 4; v < 8; v++) fit((v >> 1) & 1, v & 1, 1, fit_p[v], fit_se[v], &fit_sig[v]);
    const int V0 = 4 * ENC_EPI + REGV;
    const double *p = fit_p[V0], *se = fit_se[V0], *pc = fit_p[2 + V0], *sec = fit_se[2 + V0];
    /* parameters: 0..8 = M - I (row i, col j -> 3i+j; theta_true = M theta_gyro), 9..11 = tau about camera x, y, z [s],
       12 = rho [s per image height], 13 = k1.  pc: the common-tau fit (pc[9] = tau). */
    const double vf = nvalid / (nobs + (nobs == 0));
    /* timing (QVEL): E = epipolar-projected fit (parallax-immune), L = 2-D fit with tile intercepts (both IRLS, common tau) */
    const double *pE = fit_p[7], *sE = fit_se[7], *pL = fit_p[3], *pA = fit_p[5];
    const double tmx = dmax(dmax(pA[9], pA[10]), pA[11]), tmn = dmin(dmin(pA[9], pA[10]), pA[11]);
    *qv = (uint64_t)qlin(pE[9], -0.128, 0.12775, 1024) | (uint64_t)qlin(pL[9], -0.064, 0.0635, 256) << 10 |
          (uint64_t)qlin(pE[12], -0.032, 0.0955, 256) << 18 | (uint64_t)qlog(sE[9], -14, -7, 8) << 26 |
          (uint64_t)qlog(sE[12], -12, -5, 8) << 29 | (uint64_t)qlog(tmx - tmn, -9, -2.25, 16) << 32 |
          (uint64_t)qlog(fit_sig[2], -5, 2, 8) << 36 | (uint64_t)qlin(vf, 0, 1, 8) << 39;
    /* geometry (QANG): k1 and yaw-axis gyro scale from both fits, x/z scale (2-D fit), SEs, LK residual */
    const double lkr = sqrt(lkres / (lkresn + (lkresn == 0)));
    *qa = (uint64_t)qlin(pE[13], -0.1575, 0.1575, 64) | (uint64_t)qlin(pL[13], -0.1575, 0.1575, 64) << 6 |
          (uint64_t)qlin(pE[4], -0.03875, 0.03875, 32) << 12 | (uint64_t)qlin(pL[4], -0.03875, 0.03875, 32) << 17 |
          (uint64_t)qlin(pL[0], -0.03875, 0.03875, 32) << 22 | (uint64_t)qlin(pL[8], -0.03875, 0.03875, 32) << 27 |
          (uint64_t)qlog(sE[13], -9, -2, 8) << 32 | (uint64_t)qlog(sE[4], -11, -4, 8) << 35 |
          (uint64_t)qlog(lkr, -2, 5.5, 16) << 38;
    (void)p; (void)se; (void)pc; (void)sec;
    /* scene payload C */
    uint64_t x = 0;
    for (int b = 0; b < 4; b++) x |= (uint64_t)qlog(2.0 * sqrt(bandd2[b] / (bandn[b] + (bandn[b] == 0))), -3, 4.5, 16) << (4 * b);
    const double ns = nscene + (nscene == 0);
    const double et = eh[0] + eh[1] + eh[2] + eh[3] + 1e-300;
    x |= (uint64_t)qlin(1.0 - vf, 0, 1, 8) << 16 | (uint64_t)qlog(ncorner / ns + 1.0, 0, 12, 16) << 19 |
         (uint64_t)qlin(nocc / ns, 0, 1, 8) << 23 | (uint64_t)qlin(eh[0] / et, 0, 0.7, 8) << 26 |
         (uint64_t)qlin(eh[1] / et, 0, 0.7, 8) << 29 | (uint64_t)qlin(eh[2] / et, 0, 0.7, 8) << 32 |
         (uint64_t)qlog(tex / ns, -2, 9.25, 16) << 35 | (uint64_t)qlog(sqrt(photo2 / (nobs / NT + (nobs == 0))), -4, 3, 8) << 39;
    *qcs = x;
}

/* ---------------------------------------------------------------- step */
int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
    const int first = k == 0;
    if (first) frame0_config();
    const double wsoft = (double)((k >= WIN0) & (k <= LATCH_E));
    const int inM = (k >= WIN0 + 1) & (k <= LATCH_M);       /* frame pairs (k-1, k) inside 20..470 */
    uint64_t sig[4], colpx, ysum;
    image_pass(frame, sig, &colpx, &ysum, wsoft);
    if (first) gray0 = colpx == 0;
    ncolor += colpx;
    sYall += ysum;
    const int dup = (!first) & (sig[0] == sig_prev[0]) & (sig[1] == sig_prev[1]) & (sig[2] == sig_prev[2]) & (sig[3] == sig_prev[3]);
    for (int i = 0; i < 4; i++) sig_prev[i] = sig[i];
    /* whole-episode dropped-frame statistics */
    ndup += dup;
    const int rstart = dup & (dup_prev ^ 1);
    const int64_t gap = k - lastend;
    mingap = isel(rstart & (nruns >= 1) & (gap < mingap), gap, mingap);
    nruns += rstart;
    run = isel(dup, run + 1, 0);
    maxrun = isel(run > maxrun, run, maxrun);
    lastend = isel(dup, k, lastend);

    /* ---- IMU: integration, spectrum, periodicity, start window */
    double th[3] = {0, 0, 0}, dq[4] = {1, 0, 0, 0}, am[3] = {0, 0, 0}, gm[3] = {0, 0, 0};
    const double wprev = first ? 0.0 : 1.0;
    for (int r = 0; r < 10; r++) {
        const double *row = imu + 7 * r;
        const double *pr = r ? row - 7 : prevrow;
        const double wr = r ? 1.0 : wprev;
        const double dt = (row[0] - pr[0]) * wr;
        imu_bad += (wr > 0.5) & (fabs(row[0] - pr[0] - 0.005) > 0.001);
        double v[3], e[4], nq[4];
        for (int a = 0; a < 3; a++) {
            v[a] = 0.5 * (row[4 + a] + dsel(wr > 0.5, pr[4 + a], row[4 + a])) * dt;   /* trapezoid */
            th[a] += v[a];
            am[a] += 0.1 * row[1 + a]; gm[a] += 0.1 * row[4 + a];
        }
        qexp(v, e);
        qmul(dq, e, nq);
        for (int i = 0; i < 4; i++) dq[i] = nq[i];
        /* Haar bands and second-difference phase energy (global sample index n = 10k + r) */
        const int64_t n = 10 * k + r;
        const int ph = (int)(n & 15);
        double d2s[2] = {0, 0};
        for (int a = 0; a < 6; a++) {
            const double x = a < 3 ? row[4 + a] : row[1 + a - 3];
            psum[a] += x;
            ring[a][n & 31] = psum[a];
            for (int b = 0; b < 4; b++) {
                const int L = 1 << b;
                const double cL = (psum[a] - 2 * ring[a][(n - L) & 31] + ring[a][(n - 2 * L) & 31]) / L;
                hb[a / 3][b] += (double)inM * cL * cL;
            }
            const double d2 = x - 2 * xh1[a] + xh2[a];
            d2s[a / 3] += d2 * d2;
            xh2[a] = xh1[a]; xh1[a] = x;
        }
        eph[0][ph] += wprev * d2s[0]; eph[1][ph] += wprev * d2s[1];
        hbn += (double)inM;
    }
    for (int r = 2; r < 8; r++)
        for (int a = 0; a < 3; a++) {
            const double d1 = imu[7 * (r + 1) + 4 + a] - 2 * imu[7 * r + 4 + a] + imu[7 * (r - 1) + 4 + a];
            const double d2 = imu[7 * (r + 2) + 4 + a] - 2 * imu[7 * r + 4 + a] + imu[7 * (r - 2) + 4 + a];
            l1g += d1 * d1; l2g += d2 * d2;
        }
    for (int i = 0; i < 7; i++) prevrow[i] = imu[63 + i];
    imu_bad += (imu_count != 10) | (fabs(imu[63] - t) > 1e-6);
    const double sw = (double)(k < 20);
    for (int a = 0; a < 3; a++) { s_gm[a] += sw * gm[a]; s_am[a] += sw * am[a]; }
    /* raw gyro orientation (no integration over frame 0's window) */
    {
        double nq[4], dqf[4];
        for (int i = 0; i < 4; i++) dqf[i] = dsel(first, (double)(i == 0), dq[i]);
        qmul(qimu, dqf, nq);
        const double nn = 1.0 / sqrt(nq[0] * nq[0] + nq[1] * nq[1] + nq[2] * nq[2] + nq[3] * nq[3]);
        for (int i = 0; i < 4; i++) qimu[i] = nq[i] * nn;
    }
    /* camera-axes rotation of this frame interval and the gyro change between frame times */
    double thc[3], dwc[3], wh[3], whc[3], Rrel[9], Ri[9], RiT[9], tmp[9];
    mv3(Rci, th, thc);
    /* gyro at t_{k-1}: mean of the 5 samples t_{k-1} - 10 ms .. t_{k-1} + 10 ms (3 from the previous frame, 2 from this) */
    for (int a = 0; a < 3; a++) {
        wh[a] = 0.2 * (gtail[0][a] + gtail[1][a] + gtail[2][a] + imu[4 + a] + imu[7 + 4 + a]);
        for (int r = 0; r < 3; r++) gtail[r][a] = imu[7 * (7 + r) + 4 + a];
    }
    mv3(Rci, wh, whc);
    for (int a = 0; a < 3; a++) { dwc[a] = whc[a] - what_prev[a]; what_prev[a] = whc[a]; }
    q2R(dq, Ri);                         /* IMU(k) in IMU(k-1) axes */
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) RiT[3 * i + j] = Rci[3 * j + i];
    for (int i = 0; i < 3; i++)          /* Rrel = Rci Ri Rci^T : camera(k) in camera(k-1) axes */
        for (int j = 0; j < 3; j++) tmp[3 * i + j] = Ri[3 * i] * RiT[j] + Ri[3 * i + 1] * RiT[3 + j] + Ri[3 * i + 2] * RiT[6 + j];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Rrel[3 * i + j] = Rci[3 * i] * tmp[j] + Rci[3 * i + 1] * tmp[3 + j] + Rci[3 * i + 2] * tmp[6 + j];
    const double thn = sqrt(thc[0] * thc[0] + thc[1] * thc[1] + thc[2] * thc[2]);

    /* ---- 160x120 luma, template = previous frame */
    downsample();
    double cornn, occf, ehist[4], texm;
    template_grad(0, &cornn, &occf, ehist, &texm);
    const double f2x = 0.5 * fx, f2y = 0.5 * fy, c2x = (cx + 0.5) * 0.5 - 0.5, c2y = (cy + 0.5) * 0.5 - 0.5;
    /* prewarp: x (frame k-1) -> pi(Rrel^T x) in frame k */
    for (int v = 0; v < H2; v++)
        for (int u = 0; u < W2; u++) {
            const double x = (u - c2x) / f2x, y = (v - c2y) / f2y;
            const double p0 = Rrel[0] * x + Rrel[3] * y + Rrel[6];
            const double p1 = Rrel[1] * x + Rrel[4] * y + Rrel[7];
            const double p2 = Rrel[2] * x + Rrel[5] * y + Rrel[8];
            const double ip = 1.0 / dsel(p2 > 0.2, p2, 0.2);
            const double mx = f2x * p0 * ip + c2x, my = f2y * p1 * ip + c2y;
            MX[v][u] = (float)mx; MY[v][u] = (float)my;
            MK[v][u] = (float)((mx >= 3.0) & (mx <= W2 - 4.0) & (my >= 3.0) & (my <= H2 - 4.0) & (p2 > 0.2) &
                               (u > 0) & (u < W2 - 1) & (v > 0) & (v < H2 - 1));
        }
    /* the pending observation of pair (k-2, k-1): time-offset regressors from the centred gyro change, then accumulate */
    {
        const double *pc = fit_p[1];          /* running per-axis IRLS fit (previous frame) */
        double R = 0, Rw = 0;
        for (int t = 0; t < NT; t++) {
            for (int c = 0; c < 2; c++) {
                double es = 0;
                for (int i = 0; i < 3; i++) { pend_Z[t][c][9 + i] = pend_J[t][c][i] * dwc[i]; es += pend_Z[t][c][9 + i]; }
                pend_Z[t][c][12] = es * pend_yf[t];
            }
            const double n = AC.tn[t], in = 1.0 / (n + (n == 0));
            double pu = 0, pv = 0, cu = AC.tru[t], cv = AC.trv[t];
            for (int i = 0; i < NP; i++) {
                pu += pend_Z[t][0][i] * pc[i]; pv += pend_Z[t][1][i] * pc[i];
                cu -= AC.tzu[t][i] * pc[i]; cv -= AC.tzv[t][i] * pc[i];
            }
            const double eu = pend_rd[t][0] - pu - cu * in, ev = pend_rd[t][1] - pv - cv * in;
            R += pend_w[t] * (eu * eu + ev * ev); Rw += pend_w[t];
        }
        R = R / (Rw + (Rw == 0));
        const double use = (double)(Rw > 0);
        const double wf = dsel(FRW != 0, 1.0 / (1.0 + R / (frs / (frn + (frn == 0)) + 1e-6)), 1.0);
        frs += use * R; frn += use;
        const double wfr = dsel(frn > 30, wf, 1.0);
        for (int t = 0; t < NT; t++) acc_add(&AC, t, pend_w[t] * wfr, pend_Z[t], pend_rd[t]);
        /* epipolar projection: translation direction from the residual vs the running epipolar fit, then keep only each
           tile's flow component perpendicular to its translational flow direction A_t v (depth-independent) */
        const double *pe = fit_p[5];
        double MtM[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, Zb[NT][2][NP];
        for (int t = 0; t < NT; t++) {
            const double x = pend_xy[t][0], y = pend_xy[t][1];
            double ru = pend_rd[t][0], rv = pend_rd[t][1];
            for (int c = 0; c < 2; c++)
                for (int i = 0; i < NP; i++) Zb[t][c][i] = dsel(i >= 14, pend_J[t][c][i - 14 * (i >= 14)] * 0.05, pend_Z[t][c][i]);
            for (int i = 0; i < NP; i++) { ru -= Zb[t][0][i] * pe[i]; rv -= Zb[t][1][i] * pe[i]; }
            const double A0[3] = {-f2x, 0, f2x * x}, A1[3] = {0, -f2y, f2y * y};
            double m[3];
            for (int i = 0; i < 3; i++) m[i] = ru * A1[i] - rv * A0[i];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) MtM[3 * i + j] += pend_w[t] * m[i] * m[j];
        }
        {   /* smallest eigenvector of MtM by inverse iteration (fixed count), started from the previous estimate */
            const double tr = MtM[0] + MtM[4] + MtM[8] + 1e-30;
            double B[9];
            for (int i = 0; i < 9; i++) B[i] = MtM[i] + (double)(i % 4 == 0) * 1e-9 * tr;
            double I[9];
            I[0] = B[4] * B[8] - B[5] * B[7]; I[1] = B[2] * B[7] - B[1] * B[8]; I[2] = B[1] * B[5] - B[2] * B[4];
            I[3] = B[5] * B[6] - B[3] * B[8]; I[4] = B[0] * B[8] - B[2] * B[6]; I[5] = B[2] * B[3] - B[0] * B[5];
            I[6] = B[3] * B[7] - B[4] * B[6]; I[7] = B[1] * B[6] - B[0] * B[7]; I[8] = B[0] * B[4] - B[1] * B[3];
            double v[3] = {vhat[0], vhat[1], vhat[2]};
            for (int it = 0; it < 8; it++) {
                double u[3];
                mv3(I, v, u);
                const double nn = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                const double inn = 1.0 / dsel(nn > 1e-300, nn, 1.0);
                for (int i = 0; i < 3; i++) v[i] = dsel(nn > 1e-300, u[i] * inn, v[i]);
            }
            const double sgn = dsel(v[2] < 0, -1.0, 1.0);
            for (int i = 0; i < 3; i++) vhat[i] = sgn * v[i];
        }
        for (int t = 0; t < NT; t++) {
            const double x = pend_xy[t][0], y = pend_xy[t][1];
            const double du = -f2x * vhat[0] + f2x * x * vhat[2], dv = -f2y * vhat[1] + f2y * y * vhat[2];
            const double d2 = du * du + dv * dv, id = 1.0 / sqrt(d2 + 1e-30);
            const double nu = -dv * id, nv = du * id;
            const double wdir = d2 / (d2 + 0.01 * f2x * f2x);       /* tiles at the focus of expansion carry no direction */
            double Zp[2][NP], rp[2];
            const double o = nu * pend_rd[t][0] + nv * pend_rd[t][1];
            rp[0] = o * nu; rp[1] = o * nv;
            for (int i = 0; i < NP; i++) {
                const double zi = nu * Zb[t][0][i] + nv * Zb[t][1][i];
                Zp[0][i] = zi * nu; Zp[1][i] = zi * nv;
            }
            acc_add(&AE, t, pend_w[t] * wfr * wdir, Zp, rp);
        }
    }
    const int pairok = inM & (dup ^ 1) & (dup_prev ^ 1) & (thn < 0.25);
    double sc_d2[4] = {0, 0, 0, 0}, sc_n[4] = {0, 0, 0, 0};
    double phot = 0;
    for (int ty = 0; ty < 4; ty++)
        for (int tx = 0; tx < 4; tx++) {
            const int t = 4 * ty + tx, u0 = tx * TW, v0 = ty * TH;
            double g11 = 0, g12 = 0, g22 = 0, sm = 0, sgx = 0, sgy = 0;
            for (int v = v0; v < v0 + TH; v++)
                for (int u = u0; u < u0 + TW; u++) {
                    const double m = MK[v][u], gx = GX[v][u], gy = GY[v][u];
                    g11 += m * gx * gx; g12 += m * gx * gy; g22 += m * gy * gy; sm += m; sgx += m * gx; sgy += m * gy;
                }
            const double smi = 1.0 / (sm + (sm == 0));
            /* gradients centred (the photometric offset is estimated jointly) */
            const double h11 = g11 - sgx * sgx * smi, h12 = g12 - sgx * sgy * smi, h22 = g22 - sgy * sgy * smi;
            const double det = h11 * h22 - h12 * h12;
            const double idet = 1.0 / dsel(det > 1e-9, det, 1e-9);
            const double lmin = 0.5 * (h11 + h22) - sqrt(0.25 * (h11 - h22) * (h11 - h22) + h12 * h12);
            double dx = 0, dy = 0, stepn = 0, se2 = 0, mu = 0;
            for (int it = 0; it < NIT; it++) {
                double se = 0, bx = 0, by = 0, sq = 0;
                for (int v = v0; v < v0 + TH; v++)
                    for (int u = u0; u < u0 + TW; u++) {
                        const double xs = dclamp(MX[v][u] + dx, 0.0, W2 - 1.001), ys = dclamp(MY[v][u] + dy, 0.0, H2 - 1.001);
                        const int x0 = (int)xs, y0 = (int)ys;
                        const double ax = xs - x0, ay = ys - y0;
                        const float *r0 = &Ycur[y0][x0], *r1 = &Ycur[y0 + 1][x0];
                        const double I = (1 - ay) * ((1 - ax) * r0[0] + ax * r0[1]) + ay * ((1 - ax) * r1[0] + ax * r1[1]);
                        const double e = (I - Yprv[v][u]) * MK[v][u];
                        se += e; bx += GX[v][u] * e; by += GY[v][u] * e; sq += e * e;
                    }
                mu = se * smi;
                bx -= mu * sgx; by -= mu * sgy;
                const double ddx = -(h22 * bx - h12 * by) * idet, ddy = -(-h12 * bx + h11 * by) * idet;
                dx = dclamp(dx + ddx, -6.0, 6.0); dy = dclamp(dy + ddy, -6.0, 6.0);
                stepn = sqrt(ddx * ddx + ddy * ddy);
                se2 = sq * smi - mu * mu;
            }
            const double dn2 = dx * dx + dy * dy;
            const int ok = pairok & (sm > 0.7 * TW * TH) & (lmin * smi > 2.0) & (dn2 < 9.0) & (stepn < 0.05);
            const double w = (double)ok;
            nobs += (double)pairok; nvalid += w;
            lkres += w * se2; lkresn += w;
            sc_d2[ty] += w * dn2; sc_n[ty] += w;
            phot += w * mu * mu;
            /* regressors at the tile centre (pixel units of the 160x120 image) */
            const double uc = u0 + 0.5 * (TW - 1), vc = v0 + 0.5 * (TH - 1);
            const double x = (uc - c2x) / f2x, y = (vc - c2y) / f2y, r2 = x * x + y * y;
            const double J[2][3] = {{x * y, -(1 + x * x), y}, {1 + y * y, -x * y, -x}};
            double Z[2][NP];
            for (int c = 0; c < 2; c++) {
                const double sc = c ? f2y : f2x;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) Z[c][3 * i + j] = sc * J[c][i] * thc[j];
                for (int i = 0; i < 3; i++) pend_J[t][c][i] = sc * J[c][i];
                Z[c][9] = Z[c][10] = Z[c][11] = Z[c][12] = 0;   /* filled next frame */
            }
            /* radial distortion regressor: d/dk1 of the observed-minus-predicted flow (normalized coords) */
            {
                const double fu = J[0][0] * thc[0] + J[0][1] * thc[1] + J[0][2] * thc[2];
                const double fv = J[1][0] * thc[0] + J[1][1] * thc[1] + J[1][2] * thc[2];
                const double xf = x * fu + y * fv;
                const double ru = 2 * x * y * thc[0] - 2 * x * x * thc[1] + y * thc[2];
                const double rv = 2 * y * y * thc[0] - 2 * x * y * thc[1] - x * thc[2];
                Z[0][13] = f2x * (r2 * fu + 2 * x * xf - r2 * ru);
                Z[1][13] = f2y * (r2 * fv + 2 * y * xf - r2 * rv);
            }
            const double rd[2] = {dx, dy};
            for (int c = 0; c < 2; c++) {
                pend_rd[t][c] = rd[c];
                for (int i = 0; i < NP; i++) pend_Z[t][c][i] = Z[c][i];
            }
            pend_w[t] = w;
            pend_yf[t] = (vc + 0.5) / H2 - 0.5;
            pend_xy[t][0] = x; pend_xy[t][1] = y;
        }
    for (int b = 0; b < 4; b++) { bandd2[b] += sc_d2[b]; bandn[b] += sc_n[b]; }
    photo2 += phot;
    rot2 += (double)pairok * thn * thn * 400.0; rotn += (double)pairok;   /* (rad/s)^2 */
    /* scene stats of the template (frame k-1), frames 20..470 */
    {
        const double ws = (double)inM;
        ncorner += ws * cornn; nocc += ws * occf; tex += ws * texm; nscene += ws;
        for (int i = 0; i < 4; i++) eh[i] += ws * ehist[i];
    }
    dup_prev = dup;
    for (int v = 0; v < H2; v++)
        for (int u = 0; u < W2; u++) Yprv[v][u] = Ycur[v][u];

    /* ---- payloads (all computed every frame) */
    const double n = (double)(k + 1);
    uint64_t qv, qa, qc;
    solve_reg(&qv, &qa, &qc);
    const uint64_t Pfd = pay_fd(n), Pmed = pay_med(), x2 = pay_x2(gray0), x3 = pay_x3(), x4 = pay_x4(), qA = pay_A();

    /* ---- fuel channel (branch-free on the frame index) */
    int64_t j = (k + OFF_ST) / W_ST;
    j = isel(j > J_MAX, J_MAX, j);
    const int inG2 = (k >= G2A) & (k < G3A), inG3 = (k >= G3A) & (k < G4F), inG4 = k == G4F;
    uint64_t nb = (uint64_t)j * S_ST + 4 * P_lat;
    nb = usel(inG2, B2 + 4 * X2, nb);
    nb = usel(inG3, B3 + 4 * X3, nb);
    nb = usel(inG4, B4 + 4 * X4, nb);
    burn(nb);

    /* ---- latches */
    const int lat_med = ((k + 1 + OFF_ST) % W_ST) == 0;
    P_lat = usel(lat_med, Pmed, P_lat);
    const int lat_e = k == LATCH_E;
    X2 = usel(lat_e, x2, X2); X3 = usel(lat_e, x3, X3); X4 = usel(lat_e, x4, X4);
    const int lat_m = k == LATCH_M;
    QVEL = usel(lat_m, qv, QVEL); QANG = usel(lat_m, qa, QANG); QA = usel(lat_m, qA, QA); QC = usel(lat_m, qc, QC);

    /* ---- outputs */
    double qc4[4], qcam[4], qciI[4] = {qci[0], -qci[1], -qci[2], -qci[3]};
    qmul(qci, qimu, qc4);
    qmul(qc4, qciI, qcam);
    out[0] = fval(Pfd);
    out[1] = dsel((k >= PA0) & (k < PA1), bigval(QA), 0.0);
    out[2] = dsel((k >= PC0) & (k < PC1), bigval(QC), 0.0);
    out[3] = qcam[1]; out[4] = qcam[2]; out[5] = qcam[3]; out[6] = qcam[0];
    out[7] = dsel(k == VEL_F, mval(QVEL), 0.0); out[8] = 0; out[9] = 0;
    out[10] = dsel(k == VEL_F, mval(QANG), 0.0); out[11] = 0; out[12] = 0;
#ifdef DEBUGX
    if (first) fprintf(stderr, "PROBEI XI=%u\n", XI);
    if (lat_med) fprintf(stderr, "PROBEM k=%lld P=%llu\n", (long long)k, (unsigned long long)Pmed);
    if (lat_e) {
        double o = 0, oy = 0, ev = 0, od = 0, evy = 0, ody = 0;
        for (int i = 0; i < 7; i++) { o += e1x[i]; oy += e1y[i]; }
        for (int i = 0; i < 8; i += 2) { ev += e1x[i]; od += e1x[i + 1]; evy += e1y[i]; ody += e1y[i + 1]; }
        fprintf(stderr, "PROBEE X2=%llu X3=%llu X4=%llu\n", (unsigned long long)x2, (unsigned long long)x3, (unsigned long long)x4);
        fprintf(stderr, "RAWE blkx=%.5g blky=%.5g parx=%.5g pary=%.5g r12=%.5g r24=%.5g r48=%.5g rc12=%.5g g=%.5g,%.5g,%.5g gm=%.5g,%.5g,%.5g\n",
                e1x[7] / (o / 7), e1y[7] / (oy / 7), ev / od, evy / ody, ems[0] / ems[1], ems[1] / ems[2], ems[2] / ems[3], ec1 / ec2,
                s_am[0] / 20, s_am[1] / 20, s_am[2] / 20, s_gm[0] / 20, s_gm[1] / 20, s_gm[2] / 20);
    }
    if (lat_m) {
        fprintf(stderr, "PROBEL QVEL=%llu QANG=%llu QA=%llu QC=%llu\n", (unsigned long long)qv, (unsigned long long)qa,
                (unsigned long long)qA, (unsigned long long)qc);
        for (int v = 0; v < 8; v++) {
            const double *p = fit_p[v], *e = fit_se[v];
            fprintf(stderr, "RAWF v=%d common=%d irls=%d tx=%.6g ty=%.6g tz=%.6g rho=%.6g k1=%.6g se_tx=%.4g se_ty=%.4g se_tz=%.4g se_rho=%.4g se_k1=%.4g sig=%.4g "
                    "M=%.5g,%.5g,%.5g;%.5g,%.5g,%.5g;%.5g,%.5g,%.5g seM=%.3g,%.3g,%.3g bias=%.4g,%.4g,%.4g\n", v, (v >> 1) & 1, v & 1, p[9], p[10], p[11], p[12], p[13], e[9], e[10], e[11],
                    e[12], e[13], fit_sig[v], p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], e[0], e[4], e[8], p[14], p[15], p[16]);
        }
        fprintf(stderr, "RAWM vf=%.4g nobs=%.0f lkres=%.4g rotrms=%.4g\n", nvalid / (nobs + (nobs == 0)), nobs,
                sqrt(lkres / (lkresn + (lkresn == 0))), sqrt(rot2 / (rotn + (rotn == 0))));
        const double nn = hbn + (hbn == 0), ns = nscene + (nscene == 0), et = eh[0] + eh[1] + eh[2] + eh[3];
        double tt;
        fprintf(stderr, "RAWM hbg=%.4g,%.4g,%.4g,%.4g hba=%.4g,%.4g,%.4g,%.4g band=%.4g,%.4g,%.4g,%.4g corn=%.4g occ=%.4g eh=%.3f,%.3f,%.3f,%.3f tex=%.4g phot=%.4g "
                "ha=%.3f,%.3f,%.3f hg=%.3f,%.3f,%.3f sm=%.4g\n",
                hb[0][0] / nn, hb[0][1] / nn, hb[0][2] / nn, hb[0][3] / nn, hb[1][0] / nn, hb[1][1] / nn, hb[1][2] / nn, hb[1][3] / nn,
                2 * sqrt(bandd2[0] / (bandn[0] + 1e-300)), 2 * sqrt(bandd2[1] / (bandn[1] + 1e-300)), 2 * sqrt(bandd2[2] / (bandn[2] + 1e-300)),
                2 * sqrt(bandd2[3] / (bandn[3] + 1e-300)), ncorner / ns, nocc / ns, eh[0] / et, eh[1] / et, eh[2] / et, eh[3] / et,
                tex / ns, sqrt(photo2 / (nobs / NT + 1e-300)), harm(eph[1], 8, &tt), harm(eph[1], 5, &tt), harm(eph[1], 4, &tt),
                harm(eph[0], 8, &tt), harm(eph[0], 5, &tt), harm(eph[0], 4, &tt), l1g / l2g);
    }
    fprintf(stderr, "PROBEF k=%lld Q=%llu nb=%llu\n", (long long)k, (unsigned long long)Pfd, (unsigned long long)nb);
#endif
    k++;
    return VIOBENCH_STATUS_OK;
}
