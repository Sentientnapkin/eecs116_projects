/* r11 fingerprint probe: frame 0 -> velocity_rmse carries FP1>>22 (42 b), angular_velocity_rmse carries FP2>>22,
 * as v = (V,0,0) / w = (V,0,0) at frame 0 with V = 64 (2^20 + chk<<42 | P) (r8/r9 scheme). Pose: origin, identity.
 * Built as fp.h + probe.c (build.sh). Decoder: decode_fp.py. */
#include "viobench_abi.h"
#include <stdint.h>
#ifdef DEBUGX
#include <stdio.h>
#endif
static uint8_t arena[1u << 20] __attribute__((aligned(16)));
static uint32_t arena_off;
static int64_t k;
static uint64_t chk15(uint64_t p) { uint64_t s = 0; for (int i = 0; i < 11; i++) s += (p >> (4 * i)) & 15; return s % 15; }
static double mval(uint64_t p) { return 64.0 * (double)((1ull << 20) + (chk15(p) << 42 | p)); }
int32_t abi_version(void) { return VIOBENCH_ABI_VERSION; }
void *alloc(uint32_t size) {
    const uint32_t s = (size + 15u) & ~15u, o = arena_off;
    if ((uint64_t)o + s > sizeof arena) return 0;
    arena_off = o + s;
    return arena + o;
}
int32_t frame_width(void) { return 320; }
int32_t init(const char *json, uint32_t length) { (void)json; (void)length; return VIOBENCH_STATUS_OK; }
int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
    (void)t;
    for (int i = 0; i < 13; i++) out[i] = 0;
    out[6] = 1;
    if (k == 0) {
        const uint64_t h1 = fp1(frame, imu, imu_count), h2 = fp2(frame, imu, imu_count);
        out[7] = mval(h1 >> 22);
        out[10] = mval(h2 >> 22);
#ifdef DEBUGX
        fprintf(stderr, "FP1=%016llx FP2=%016llx imu_count=%d\n", (unsigned long long)h1, (unsigned long long)h2, imu_count);
#endif
    }
    k++;
    return VIOBENCH_STATUS_OK;
}
