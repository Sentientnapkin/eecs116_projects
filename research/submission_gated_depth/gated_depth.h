/* Runs inside the VIO guest using only the current and earlier sensor data. */
float *depth_input(void);
float *depth_output(void);
void depth_infer(void);

#ifndef GD_TRACE
#define GD_TRACE 0
#endif
#ifndef GD_FORCE
#define GD_FORCE 0
#endif
enum { GD_GATE_FRAME = 8, GD_WIDTH = 128, GD_HEIGHT = 96 };
static struct {
    const uint8_t *rgb;
    double start, time, gyro_time, gyro[3], rotation[9], first_camera[9], first_pos[3];
    int frame, have_gyro, have_anchor, enabled, inferences;
} gd;

static void gd_reset(void) {
    memset(&gd, 0, sizeof gd);
    memcpy(gd.rotation, I3, sizeof gd.rotation);
    gd.frame = -1;
    memset(md_id, 0, sizeof md_id);
}

static void gd_rotate_to(double time) {
    if (gd.have_gyro && time > gd.gyro_time) {
        double dt = time - gd.gyro_time;
        double w[3] = {gd.gyro[0] * dt, gd.gyro[1] * dt, gd.gyro[2] * dt};
        rot_right(gd.rotation, w);
        gd.gyro_time = time;
    }
}

static void gd_begin(double time, const uint8_t *rgb, const double *imu, int count) {
    if (++gd.frame == 0)
        gd.start = time;
    gd.rgb = rgb;
    gd.time = time;
    if (gd.frame > GD_GATE_FRAME)
        return;
    for (int i = 0; i < count; ++i) {
        const double *sample = imu + 7*i;
        if (!isfinite(sample[0]) || sample[0] > time ||
            (gd.have_gyro && sample[0] < gd.gyro_time) ||
            !isfinite(sample[4]) || !isfinite(sample[5]) || !isfinite(sample[6]))
            continue;
        gd_rotate_to(sample[0]);
        memcpy(gd.gyro, sample + 4, sizeof gd.gyro);
        gd.gyro_time = sample[0];
        gd.have_gyro = 1;
    }
    gd_rotate_to(time);
}

static void gd_observe_output(const double *out) {
    if (gd.frame == 0 && gd.have_gyro && nclones && clones[0].id == 0) {
        m3mul(gd.rotation, R_bc, gd.first_camera);
        memcpy(gd.first_pos, out, sizeof gd.first_pos);
        gd.have_anchor = 1;
    }
    if (gd.frame != GD_GATE_FRAME || !gd.have_anchor)
        return;

    double camera[9], rr[9], displacement[3], translated[3];
    m3mul(gd.rotation, R_bc, camera);
    m3tmul(camera, gd.first_camera, rr);
    for (int i = 0; i < 3; ++i)
        displacement[i] = out[i] - gd.first_pos[i];
    const double distance = sqrt(displacement[0]*displacement[0] +
                                 displacement[1]*displacement[1] +
                                 displacement[2]*displacement[2]);
    m3vec(rr, displacement, translated);

    double ratios[MAX_TRACKS];
    int tracked = 0, valid = 0, supported = 0;
    if (distance >= 0.025) {
        for (int i = 0; i < MAX_TRACKS; ++i) {
            const Track *track = &tracks[i];
            if (!track->alive)
                continue;
            const Obs *obs = &track->obs;
            for (int j = 0; j < obs->n; ++j) {
                if (obs->cid[j] != 0)
                    continue;
                ++tracked;
                const double ray[3] = {obs->x[j], obs->y[j], 1};
                double derotated[3], near[3];
                m3vec(rr, ray, derotated);
                for (int axis = 0; axis < 3; ++axis)
                    near[axis] = 4 * derotated[axis] - translated[axis];
                if (derotated[2] <= 0.1 || near[2] <= 0.1)
                    break;
                ++valid;
                const double u = fx * derotated[0]/derotated[2];
                const double v = fy * derotated[1]/derotated[2];
                const double dx = 0.4 * (fx * near[0]/near[2] - u);
                const double dy = 0.4 * (fy * near[1]/near[2] - v);
                const double ax = 0.4 * (track->x - cx - u);
                const double ay = 0.4 * (track->y - cy - v);
                const double length2 = dx*dx + dy*dy;
                const double dot = ax*dx + ay*dy;
                const double cross = ax*dy - ay*dx;
                if (length2 > 0.65*0.65 && cross*cross < length2 && dot > 0) {
                    const double ratio = dot / length2;
                    int k = supported++;
                    for (; k > 0 && ratios[k-1] > ratio; --k)
                        ratios[k] = ratios[k-1];
                    ratios[k] = ratio;
                }
                break;
            }
        }
    }
    double median = 0;
    if (supported)
        median = (ratios[supported/2] + ratios[(supported-1)/2]) * 0.5;
    gd.enabled = GD_FORCE || (tracked >= 12 && supported >= 8 &&
                              2 * supported >= valid && median < 1);
#if GD_TRACE
    fprintf(stderr, "GD_GATE %d %d %d %d %.9g %.9g\n",
            gd.enabled, tracked, valid, supported, distance, median);
#endif
}

static void gd_prepare_depth(void) {
    float *input = depth_input();
    const int plane = GD_WIDTH * GD_HEIGHT;
    const double fx_small = 0.4*fx, fy_small = 0.4*fy;
    const double cx_small = 0.4*(cx + 0.5) - 0.5, cy_small = 0.4*(cy + 0.5) - 0.5;
    for (int y = 0; y < GD_HEIGHT; ++y) {
        for (int x = 0; x < GD_WIDTH; ++x) {
            int sum = 0;
            for (int i = 0; i < 3; ++i) {
                const int wy = ((y & 1) ? i == 0 : i == 2) ? 1 : 2;
                for (int j = 0; j < 3; ++j) {
                    const int wx = ((x & 1) ? j == 0 : j == 2) ? 1 : 2;
                    const uint8_t *p = gd.rgb + 3*((5*y/2+i)*320 + 5*x/2+j);
                    sum += wy*wx*(p[0] + p[1] + p[2]);
                }
            }
            const int idx = y*GD_WIDTH + x;
            input[idx] = ((sum + 37)/75) * (1.0f/255.0f);
            input[plane + idx] = (float)((x - cx_small)/fx_small);
            input[2*plane + idx] = (float)((y - cy_small)/fy_small);
        }
    }
    depth_infer();

    const float *log_z = depth_output();
    float depth[(GD_WIDTH/2)*(GD_HEIGHT/2)];
    for (int i = 0; i < plane/4; ++i)
        depth[i] = expf(log_z[i]);
    const int width = GD_WIDTH/2, height = GD_HEIGHT/2;
    for (int y = 0; y < GD_HEIGHT; ++y) {
        float v = fmaxf(0, 0.5f*y - 0.25f);
        int y0 = (int)v, y1 = y0 + (y0 + 1 < height);
        float dv = v - y0;
        for (int x = 0; x < GD_WIDTH; ++x) {
            float u = fmaxf(0, 0.5f*x - 0.25f);
            int x0 = (int)u, x1 = x0 + (x0 + 1 < width);
            float du = u - x0;
            float top = depth[y0*width+x0]*(1-du) + depth[y0*width+x1]*du;
            float bottom = depth[y1*width+x0]*(1-du) + depth[y1*width+x1]*du;
            md_buffer[y*GD_WIDTH+x] = top*(1-dv) + bottom*dv;
        }
    }
}

static void gd_snapshot(int id) {
    if (gd.enabled && gd.frame > GD_GATE_FRAME && gd.time - gd.start < 2.0) {
        gd_prepare_depth();
        md_stamp = 0;
        ++gd.inferences;
#if GD_TRACE
        fprintf(stderr, "GD_INFER %d %d\n", gd.frame, id);
#endif
    } else {
        md_stamp = -1;
    }
    md_snapshot(id);
}
