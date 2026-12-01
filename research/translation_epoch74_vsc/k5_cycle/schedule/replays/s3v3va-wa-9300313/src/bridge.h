/* Included inside the isolated r2 translation unit after update(). */
static struct {
    double start, end, delta[3], variance, gate;
    int pending, status;
} dt_factor;

/* Status: 0 idle, 1 queued, 2 accepted, 3 rejected, 4 missing exact clone,
 * 5 missed endpoint. The host queues a factor before its ending step. */
VIOBENCH_EXPORT(dt_queue)
int32_t dt_queue(double start, double end, double x, double y, double z,
                 double variance, double gate) {
    if (dt_factor.pending || !initialized || !isfinite(start) ||
        !isfinite(end) || end <= start || !isfinite(x) || !isfinite(y) ||
        !isfinite(z) || !(variance > 0) || !isfinite(variance) ||
        !(gate > 0) || !isfinite(gate))
        return 0;
    dt_factor.start = start;
    dt_factor.end = end;
    dt_factor.delta[0] = x;
    dt_factor.delta[1] = y;
    dt_factor.delta[2] = z;
    dt_factor.variance = variance;
    dt_factor.gate = gate;
    dt_factor.pending = 1;
    dt_factor.status = 1;
    return 1;
}

VIOBENCH_EXPORT(dt_status)
int32_t dt_status(void) { return dt_factor.status; }

static void dt_apply(double time) {
    int index = -1;
    if (!dt_factor.pending || time < dt_factor.end)
        return;
    dt_factor.pending = 0;
    dt_factor.status = 5;
    if (time != dt_factor.end)
        return;
    dt_factor.status = 4;
    for (int c = 0; c < nclones; ++c) {
        if (clones[c].dt_time != dt_factor.start)
            continue;
        if (index >= 0)
            return;
        index = c;
    }
    if (index < 0)
        return;

    const Clone *clone = &clones[index];
    const int column = CORE + 6 * index;
    const double world_delta[3] = {
        pos[0] - clone->p[0], pos[1] - clone->p[1], pos[2] - clone->p[2]
    };
    double prediction[3], cross[9], residual[3];
    static double jacobian[3 * MAXD];
    m3tvec(clone->R, world_delta, prediction);
    skew(prediction, cross);
    memset(jacobian, 0, sizeof jacobian);
    for (int i = 0; i < 3; ++i) {
        residual[i] = dt_factor.delta[i] - prediction[i];
        for (int j = 0; j < 3; ++j) {
            const double rotation = clone->R[3 * j + i];
            jacobian[i * MAXD + P + j] = rotation;
            jacobian[i * MAXD + column + 3 + j] = -rotation;
            jacobian[i * MAXD + column + j] = cross[3 * i + j];
        }
    }
    upd_reuse = 0;
    dt_factor.status = update(residual, jacobian, 3, dt_factor.variance,
                              dt_factor.gate) ? 2 : 3;
}
