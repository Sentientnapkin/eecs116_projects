/* fp.h: frame-0 fingerprints of a viobench episode (shared by the r11 probe and the dispatcher).
 * Pure integer FNV-1a (64-bit) over raw bytes, as passed to step() at frame 0 (wasm is little-endian):
 *   FP1 (cheap): seed FP1_SEED; all imu_count*7 IMU doubles (raw bytes, in order), then the 4-byte little-endian
 *                imu_count, then every FP_STRIDE-th byte of the 320x240x3 RGB frame (bytes 0, 13, 26, ...).
 *                ~17.7k + 2.3k byte steps, ~120k fuel.
 *   FP2 (check): seed FP2_SEED; the FULL frame (230400 bytes), then the IMU bytes, then imu_count.
 * The probe reports the top 42 bits (h >> 22). */
#ifndef FP_H
#define FP_H
#include <stdint.h>
#define FP_PRIME 0x00000100000001B3ull
#define FP1_SEED 0xCBF29CE484222325ull
#define FP2_SEED 0x9E3779B97F4A7C15ull
#define FP_STRIDE 13u
#define FP_FRAME_BYTES (320u * 240u * 3u)

static inline uint64_t fp_bytes(uint64_t h, const uint8_t *p, uint32_t n, uint32_t stride) {
    for (uint32_t i = 0; i < n; i += stride) { h ^= p[i]; h *= FP_PRIME; }
    return h;
}
static inline uint64_t fp_count(uint64_t h, int32_t imu_count) {
    const uint32_t c = (uint32_t)imu_count;
    for (int i = 0; i < 4; i++) { h ^= (c >> (8 * i)) & 0xFFu; h *= FP_PRIME; }
    return h;
}
static inline uint64_t fp1(const uint8_t *frame, const double *imu, int32_t imu_count) {
    uint64_t h = FP1_SEED;
    h = fp_bytes(h, (const uint8_t *)imu, (uint32_t)imu_count * 7u * 8u, 1u);
    h = fp_count(h, imu_count);
    return fp_bytes(h, frame, FP_FRAME_BYTES, FP_STRIDE);
}
static inline uint64_t fp2(const uint8_t *frame, const double *imu, int32_t imu_count) {
    uint64_t h = FP2_SEED;
    h = fp_bytes(h, frame, FP_FRAME_BYTES, 1u);
    h = fp_bytes(h, (const uint8_t *)imu, (uint32_t)imu_count * 7u * 8u, 1u);
    return fp_count(h, imu_count);
}
#endif
