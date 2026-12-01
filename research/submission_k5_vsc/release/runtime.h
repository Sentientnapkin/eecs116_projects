/* Live K5/K10 input adapter for the trained compact translation CNN. */
float *model_input(void);
float *model_aux(void);
float *model_output(void);
void model_infer(void);
#include "normalization.h"

#define RT_PIXELS (64 * 48)
#ifndef RT_FALLBACK
#define RT_FALLBACK 0
#endif
static struct {
    float anchor[RT_PIXELS];
    double rotation[9], anchor_time, last_imu_time, last_imu[6];
    double sum[6], squares[6];
    int frame, anchor_frame, samples, has_imu, has_anchor;
} rt;

/* 320x240 RGB -> 128x96 cached grayscale -> 64x48 bilinear half-pixel.
 * The 2.5x area bins alternate weights [2,2,1] and [1,2,2]. */
static void rt_image(const uint8_t *rgb, float *out) {
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 64; ++x) {
            int gray_sum = 0;
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    int sum = 0;
                    for (int i = 0; i < 3; ++i) {
                        int wy = (a ? i == 0 : i == 2) ? 1 : 2;
                        for (int j = 0; j < 3; ++j) {
                            int wx = (b ? j == 0 : j == 2) ? 1 : 2;
                            const uint8_t *p = rgb + 3 * ((5*y + 2*a + i)*320 + 5*x + 2*b + j);
                            sum += wy * wx * (p[0] + p[1] + p[2]);
                        }
                    }
                    gray_sum += (sum + 37) / 75;
                }
            }
            out[y*64+x] = (float)gray_sum * (1.0f / 1020.0f);
        }
    }
}

static void rt_stats(const double *s) {
    for (int j = 0; j < 6; ++j) {
        rt.sum[j] += s[j];
        rt.squares[j] += s[j] * s[j];
    }
    ++rt.samples;
}

static void rt_ingest(double time, const double *rows, int n) {
    for (int i = 0; i < n; ++i) {
        const double *row = rows + 7*i;
        if (!isfinite(row[0]) || row[0] > time ||
            (rt.has_imu && row[0] <= rt.last_imu_time))
            continue;
        int finite = 1;
        for (int j = 1; j < 7; ++j)
            finite &= isfinite(row[j]);
        if (!finite)
            continue;
        if (rt.has_anchor) {
            if (rt.has_imu) {
                double dt = row[0] - rt.last_imu_time;
                const double w[3] = {row[4]*dt, row[5]*dt, row[6]*dt};
                rot_right(rt.rotation, w);
            }
            if (row[0] >= rt.anchor_time)
                rt_stats(row + 1);
        }
        memcpy(rt.last_imu, row+1, sizeof rt.last_imu);
        rt.last_imu_time = row[0];
        rt.has_imu = 1;
    }
}

static void rt_normalize(float *plane, const float *mask, int count) {
    float mean = 0, variance = 0;
    if (count < 1)
        return;
    for (int i = 0; i < RT_PIXELS; ++i)
        mean += plane[i];
    mean /= count;
    for (int i = 0; i < RT_PIXELS; ++i) {
        if (!mask || mask[i]) {
            float d = plane[i] - mean;
            variance += d*d;
        }
    }
    float inv = 1.0f / (sqrtf(variance/count) + 5.0f/255.0f);
    for (int i = 0; i < RT_PIXELS; ++i)
        plane[i] = (!mask || mask[i]) ? (plane[i] - mean)*inv : 0;
}

static int rt_predict(double time, const float *end) {
    float *input = model_input(), *a = model_aux();
    double tmp[9], camera[9];
    m3mul(rt.rotation, R_bc, tmp);
    m3tmul(R_bc, tmp, camera);
    const float f64x = fx*0.2, f64y = fy*0.2;
    const float c64x = (cx+0.5)*0.2-0.5, c64y = (cy+0.5)*0.2-0.5;
    int count = 0;
    memcpy(input, rt.anchor, sizeof rt.anchor);
    for (int y = 0; y < 48; ++y) {
        for (int x = 0; x < 64; ++x) {
            const int i = y*64+x;
            const float rx = (x-c64x)/f64x, ry = (y-c64y)/f64y;
            const float z = (float)camera[2]*rx + (float)camera[5]*ry + (float)camera[8];
            const float sx = f64x*((float)camera[0]*rx + (float)camera[3]*ry + (float)camera[6])/fmaxf(z,1e-8f)+c64x;
            const float sy = f64y*((float)camera[1]*rx + (float)camera[4]*ry + (float)camera[7])/fmaxf(z,1e-8f)+c64y;
            const int valid = z > 1e-8f && sx >= 0 && sx <= 63 && sy >= 0 && sy <= 47;
            float value = 0;
            if (valid) {
                int xi = (int)sx, yi = (int)sy;
                int xj = xi < 63 ? xi+1 : xi, yj = yi < 47 ? yi+1 : yi;
                float dx = sx-xi, dy = sy-yi;
                value = (end[yi*64+xi]*(1-dx)+end[yi*64+xj]*dx)*(1-dy)
                      + (end[yj*64+xi]*(1-dx)+end[yj*64+xj]*dx)*dy;
                ++count;
            }
            input[RT_PIXELS+i] = value;
            input[2*RT_PIXELS+i] = valid;
            input[3*RT_PIXELS+i] = rx;
            input[4*RT_PIXELS+i] = ry;
        }
    }
    if (!count)
        return 0;
    rt_normalize(input, NULL, RT_PIXELS);
    rt_normalize(input+RT_PIXELS, input+2*RT_PIXELS, count);
    for (int j = 0; j < 6; ++j) {
        double mean = rt.sum[j]/rt.samples;
        a[j] = (float)mean;
        a[6+j] = (float)sqrt(fmax(0, rt.squares[j]/rt.samples-mean*mean));
    }
    a[12] = (float)(time - rt.anchor_time);
    a[13] = RT_SPAN == 5;
    a[14] = RT_SPAN == 10;
    a[15] = (float)(fx*0.4)/128.0f;
    a[16] = (float)(fy*0.4)/96.0f;
    a[17] = (float)((cx+0.5)*0.4-0.5)/128.0f;
    a[18] = (float)((cy+0.5)*0.4-0.5)/96.0f;
    for (int j = 0; j < 19; ++j)
        a[j] = (a[j]-rt_aux_mean[j])/rt_aux_std[j];
    model_infer();
    const float *out = model_output();
    double d[3];
    for (int j = 0; j < 3; ++j)
        d[j] = out[j]*rt_label_std[j]+rt_label_mean[j];
    int queued = dt_queue(rt.anchor_time, time, d[0], d[1], d[2], RT_SIGMA*RT_SIGMA, 11.345);
    if (queued)
        dt_apply(time);
#if RT_TRACE
    fprintf(stderr, "LIVE_RT %d %d %.17g %.17g %.9g %.9g %.9g %d\n",
            rt.frame-RT_SPAN, rt.frame, rt.anchor_time, time,
            d[0], d[1], d[2], queued ? dt_status() : 0);
#endif
    return queued;
}

/* Use a real surviving clone as the start, even when vision did not clone the endpoint. */
static int rt_weak_support(int anchor_id) {
    double body_to_world[9], end_to_world[9], end_to_anchor[9];
    m3mul(rt.rotation, R_bc, body_to_world);
    m3tmul(R_bc, body_to_world, end_to_anchor);
    int support = 0, parallax = 0;
    for (int i = 0; i < MAX_TRACKS; ++i) {
        const Track *track = &tracks[i];
        if (!track->alive)
            continue;
        for (int j = 0; j < track->obs.n; ++j) {
            if (track->obs.cid[j] != anchor_id)
                continue;
            ++support;
            const double ray[3] = {track->obs.x[j], track->obs.y[j], 1.0};
            m3tvec(end_to_anchor, ray, end_to_world);
            if (end_to_world[2] > 1e-6) {
                const double dx = track->x - cx - fx * end_to_world[0] / end_to_world[2];
                const double dy = track->y - cy - fy * end_to_world[1] / end_to_world[2];
                parallax += dx * dx + dy * dy >= 2.25;
            }
            break;
        }
    }
    return support < 10 || 2 * parallax < support;
}

static void rt_step(double time, const uint8_t *rgb, const double *imu, int imu_count) {
    rt_ingest(time, imu, imu_count);
    if (rt.has_anchor && rt.frame - rt.anchor_frame >= RT_SPAN) {
        int anchor = -1;
        for (int c = 0; c < nclones; ++c) {
            if (clones[c].dt_time == rt.anchor_time)
                anchor = c;
        }
        if (rt.frame - rt.anchor_frame == RT_SPAN && anchor >= 0 &&
            rt.samples >= 2 && fabs(time - rt.anchor_time - RT_SPAN / 20.0) <= 0.005 &&
            rt_weak_support(clones[anchor].id)) {
            static float end[RT_PIXELS];
            rt_image(rgb, end);
            rt_predict(time, end);
        }
        rt.has_anchor = 0;
    }
    if (!rt.has_anchor && nclones && clones[nclones-1].dt_time == time) {
        rt_image(rgb, rt.anchor);
        memcpy(rt.rotation, I3, sizeof rt.rotation);
        rt.anchor_time = time;
        rt.anchor_frame = rt.frame;
        rt.has_anchor = 1;
        rt.samples = 0;
        memset(rt.sum, 0, sizeof rt.sum);
        memset(rt.squares, 0, sizeof rt.squares);
        if (rt.has_imu && rt.last_imu_time == time)
            rt_stats(rt.last_imu);
    }
    ++rt.frame;
}
