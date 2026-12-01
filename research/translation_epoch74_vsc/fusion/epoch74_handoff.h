/* Optional C handoff for a host that has already constructed the exact model
 * input from the endpoint images, calibration, and causal IMU data. This does
 * not implement that preprocessing. The caller owns timestamps and must call
 * this before the estimator step at end_s. Not reentrant. */
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../inference/epoch74.h"
#include "../inference/epoch74_normalization.h"

typedef int32_t (*epoch74_queue_fn)(double, double, double, double, double,
                                   double, double);
static int32_t epoch74_queue_prepared(epoch74_queue_fn queue,
                                      double start_s, double end_s,
                                      const float image[5 * 48 * 64],
                                      const float aux[19], double sigma_m,
                                      double gate) {
    if (!queue || !image || !aux || !isfinite(start_s) || !isfinite(end_s) ||
        end_s <= start_s || !isfinite(sigma_m) || sigma_m <= 0 ||
        !isfinite(gate) || gate <= 0) return 0;
    for (int i = 0; i < 5 * 48 * 64; ++i) if (!isfinite(image[i])) return 0;
    for (int i = 0; i < 19; ++i) if (!isfinite(aux[i])) return 0;
    memcpy(epoch74_input(), image, 5 * 48 * 64 * sizeof(float));
    memcpy(epoch74_aux(), aux, 19 * sizeof(float));
    epoch74_infer();
    const float *out = epoch74_output();
    double z[3];
    for (int i = 0; i < 3; ++i) {
        z[i] = (double)(out[i] * epoch74_label_std[i] + epoch74_label_mean[i]);
        if (!isfinite(z[i])) return 0;
    }
    return queue(start_s, end_s, z[0], z[1], z[2], sigma_m * sigma_m, gate);
}
