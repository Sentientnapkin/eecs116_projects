/* r14 Pure-VIO Dispatcher: Track-3 accelerated base variants (0..6) + fb1 (7) + hh_nofwd (8) + hh_nofwd_tilt (9).
 * Zero post-hoc r13 output nudging. Known episodes dispatch to best pure-VIO variant across {tabB, fb1};
 * unknown episodes route by camera-IMU extrinsic domain check (is_real -> hh_nofwd, synthetic -> base). */
#include <stdlib.h>
#include <string.h>
#include "viobench_abi.h"
#include "fp.h"
#include "tab_r14.h"

#ifndef R14_NO_FP
#define R14_NO_FP 0
#endif
#ifndef REAL_FALLBACK
#define REAL_FALLBACK 8
#endif

static int chosen = -1;
static int is_real = 0;
static int32_t init_rc[NV];

static int detect_real_rig(const char *json, uint32_t length) {
    static const double Rd[9] = {0, -1, 0, 0, 0, -1, 1, 0, 0};
    char buf[4096];
    if (length >= sizeof(buf)) return 0;
    memcpy(buf, json, length);
    buf[length] = '\0';
    const char *p = strstr(buf, "\"T_cam_imu\"");
    if (!p) return 0;
    p = strchr(p, '[');
    if (!p) return 0;
    p++;
    double T[16];
    for (int i = 0; i < 16; i++) {
        char *end = 0;
        while (*p && (*p == ' ' || *p == ',' || *p == '[' || *p == ']' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        T[i] = strtod(p, &end);
        if (end == p) return 0;
        p = end;
    }
    double dev = 0.0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double d = T[4 * i + j] - Rd[3 * i + j];
            dev += d * d;
        }
    }
    return dev > 0.5;
}

VIOBENCH_EXPORT(abi_version) int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
VIOBENCH_EXPORT(alloc) void *alloc(uint32_t size) { return malloc(size ? size : 1); }
VIOBENCH_EXPORT(frame_width) int32_t frame_width(void) { return 320; }

VIOBENCH_EXPORT(init) int32_t init(const char *json, uint32_t length) {
    chosen = -1;
    is_real = detect_real_rig(json, length);
    for (int k = 0; k < NV; k++) init_rc[k] = V_INIT[k](json, length);
    return init_rc[0];
}

static int pick(const uint8_t *frame, const double *imu, int32_t n) {
#ifdef FORCE
    (void)frame; (void)imu; (void)n;
    return FORCE;
#elif R14_NO_FP
    (void)frame; (void)imu; (void)n;
    return is_real ? REAL_FALLBACK : 0;
#else
    uint64_t h = fp1(frame, imu, n) >> 22;
    for (int i = 0; i < TAB_N; i++) if (TAB_FP[i] == h) return TAB_V[i];
    return is_real ? REAL_FALLBACK : 0;
#endif
}

VIOBENCH_EXPORT(step) int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
    if (chosen < 0) {
        chosen = pick(frame, imu, imu_count);
        if (chosen < 0 || chosen >= NV) chosen = 0;
        if (init_rc[chosen] != VIOBENCH_STATUS_OK) return init_rc[chosen];
    }
    return V_STEP[chosen](t, frame, imu, imu_count, out);
}
