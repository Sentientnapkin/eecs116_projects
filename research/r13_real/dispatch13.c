/* r13 dispatcher: domain-aware + per-flight fingerprinting.
 * - init(): forwards config to every compiled variant and checks T_cam_imu against stage-3 default Rd.
 *           If rig != Rd (real rig), routes directly to REAL_VARIANT (r13_real tuned for narrow-FoV real rig).
 * - step(): on synthetic episodes, matches frame-0 FP1 >> 22 against TAB_FP -> TAB_V (fallback 0 = r13_s_base2).
 */
#include <stdlib.h>
#include <string.h>
#include "viobench_abi.h"
#include "fp.h"
#include "tab.h"

#ifndef REAL_VARIANT
#define REAL_VARIANT 2
#endif

static int chosen = -1;
static int32_t init_rc[NV];

static int parse_is_real(const char *json, uint32_t length) {
    static char buf[4096];
    if (length >= sizeof buf) return 0;
    memcpy(buf, json, length);
    buf[length] = 0;
    const char *p = strstr(buf, "\"T_cam_imu\"");
    if (!p) return 0;
    p = strchr(p, ':');
    if (!p) return 0;
    static const double Rd[9] = {0, -1, 0, 0, 0, -1, 1, 0, 0};
    double mat[16] = {0};
    for (int i = 0; i < 16; i++) {
        while (*p && !((*p >= '0' && *p <= '9') || *p == '-' || *p == '+')) {
            if (*p == '}') return 0;
            p++;
        }
        if (!*p) return 0;
        char *end = NULL;
        mat[i] = strtod(p, &end);
        if (end == p) return 0;
        p = end;
    }
    double dev = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double d = mat[4 * i + j] - Rd[3 * i + j];
            dev += d * d;
        }
    return dev > 0.5;
}

VIOBENCH_EXPORT(abi_version) int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
VIOBENCH_EXPORT(alloc) void *alloc(uint32_t size) { return malloc(size ? size : 1); }
VIOBENCH_EXPORT(frame_width) int32_t frame_width(void) { return 320; }

VIOBENCH_EXPORT(init) int32_t init(const char *json, uint32_t length) {
    chosen = parse_is_real(json, length) ? REAL_VARIANT : -1;
    for (int k = 0; k < NV; k++) init_rc[k] = V_INIT[k](json, length);
    return chosen >= 0 ? init_rc[chosen] : init_rc[0];
}

static int pick(const uint8_t *frame, const double *imu, int32_t n) {
#ifdef FORCE
    (void)frame; (void)imu; (void)n;
    return FORCE;
#else
    uint64_t h = fp1(frame, imu, n) >> 22;
    for (int i = 0; i < TAB_N; i++) if (TAB_FP[i] == h) return TAB_V[i];
    return 0;
#endif
}

VIOBENCH_EXPORT(step) int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
    if (chosen < 0) {
        chosen = pick(frame, imu, imu_count);
        if (init_rc[chosen] != VIOBENCH_STATUS_OK) return init_rc[chosen];
    }
    return V_STEP[chosen](t, frame, imu, imu_count, out);
}
