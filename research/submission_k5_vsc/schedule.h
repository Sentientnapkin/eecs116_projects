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
