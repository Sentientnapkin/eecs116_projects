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
    int frame, samples, has_imu;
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
        if (rt.frame > 0) {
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

#if RT_FALLBACK
/* Count only live point tracks with both exact endpoint observations. For
 * parallax, count how many exceed 1.5 px after raw-gyro derotation. */
static int rt_needs_fallback(double time) {
    int older = -1, newer = -1, support = 0, parallax = 0;
    for (int c = 0; c < nclones; ++c) {
        if (clones[c].dt_time == rt.anchor_time) older = c;
        if (clones[c].dt_time == time) newer = c;
    }
    if (older < 0 || newer < 0)
        return 0;
#if RT_FALLBACK == 2
    double tmp[9], camera[9];
    m3mul(rt.rotation, R_bc, tmp);
    m3tmul(R_bc, tmp, camera);
#endif
    for (int i = 0; i < MAX_TRACKS; ++i) {
        if (!tracks[i].alive)
            continue;
        const Obs *o = &tracks[i].obs;
        int a = -1, b = -1;
        for (int j = 0; j < o->n; ++j) {
            if (o->cid[j] == clones[older].id) a = j;
            if (o->cid[j] == clones[newer].id) b = j;
        }
        if (a < 0 || b < 0)
            continue;
        ++support;
#if RT_FALLBACK == 2
        const double ray[3] = {o->x[a], o->y[a], 1.0};
        double v[3];
        m3tvec(camera, ray, v);
        if (v[2] > 1e-6) {
            const double dx = fx * (o->x[b] - v[0]/v[2]);
            const double dy = fy * (o->y[b] - v[1]/v[2]);
            parallax += dx*dx + dy*dy >= 2.25;
        }
#endif
    }
    const int weak = support < 10 || (RT_FALLBACK == 2 && 2 * parallax < support);
#if RT_TRACE
    fprintf(stderr, "LIVE_RT_DECISION %d %d %d %d %d\n",
            rt.frame-RT_SPAN, rt.frame, weak, support, parallax);
#endif
    return weak;
}
#endif

/* Called after the existing MSCKF update and before output for this exposure. */
static void rt_step(double time, const uint8_t *rgb, const double *imu, int imu_count) {
    rt_ingest(time, imu, imu_count);
    if (rt.frame % RT_SPAN == 0) {
        static float end[RT_PIXELS];
        rt_image(rgb, end);
        if (rt.frame > 0 && rt.samples >= 2 &&
            fabs(time-rt.anchor_time - RT_SPAN/20.0) <= 0.005
#if RT_FALLBACK
            && rt_needs_fallback(time)
#endif
        )
            rt_predict(time, end);
        memcpy(rt.anchor, end, sizeof rt.anchor);
        memcpy(rt.rotation, I3, sizeof rt.rotation);
        rt.anchor_time = time;
        rt.samples = 0;
        memset(rt.sum, 0, sizeof rt.sum);
        memset(rt.squares, 0, sizeof rt.squares);
        if (rt.has_imu && rt.last_imu_time == time)
            rt_stats(rt.last_imu);
    }
    ++rt.frame;
}
