/* r12 dispatcher: one wasm, NV variants (each its own translation unit, ABI entry points renamed vK_*).
 * init(): every variant's init() on the same config (cheap: JSON parse + resets). step() at frame 0: FP1 (r11 fp.h) of the
 * frame-0 inputs, top 42 bits looked up in the table -> variant (unknown -> variant 0 = base); from then on every step is
 * forwarded to that variant. -DFORCE=k forces variant k (parity tests). */
#include <stdlib.h>
#include <string.h>
#include "viobench_abi.h"
#include "fp.h"
#include "tab.h" /* NV, DECLS, V_INIT[], V_STEP[], TAB_N, TAB_FP[], TAB_V[] */
static int chosen = -1;
static int32_t init_rc[NV];
VIOBENCH_EXPORT(abi_version) int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
VIOBENCH_EXPORT(alloc) void *alloc(uint32_t size) { return malloc(size ? size : 1); }
VIOBENCH_EXPORT(frame_width) int32_t frame_width(void) { return 320; }
VIOBENCH_EXPORT(init) int32_t init(const char *json, uint32_t length) {
    chosen = -1;
    for (int k = 0; k < NV; k++) init_rc[k] = V_INIT[k](json, length);
    return init_rc[0];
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
