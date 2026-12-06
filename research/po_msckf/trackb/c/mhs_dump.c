/* ===== MHS: dedicated long-segment detector (gradient-orientation Hough-lite, half-res), dump part ===== */
#ifndef MHL
#define MHL 0
#endif
#ifndef MHS_G
#define MHS_G 120        /* |gx|+|gy| threshold (Sobel, half-res) */
#endif
#ifndef MHS_MINLEN
#define MHS_MINLEN 16.0  /* px at the 320x240 half-res image (16 -> 32 full-res); sweep offline */
#endif
#ifndef MHS_EV
#define MHS_EV 8
#endif
#ifndef MHS_PH
#define MHS_PH 3
#endif
#ifndef MHS_DUMP
#define MHS_DUMP 0
#endif
#if MHL
#define MHS_NP 9600
#define MHS_K 24
static short mhx_px[MHS_NP], mhx_py[MHS_NP]; static short mhx_gx[MHS_NP], mhx_gy[MHS_NP]; static float mhx_gn[MHS_NP];
static short mhx_map[160 * 120];
static short mhx_stk[MHS_NP]; static short mhx_mem[MHS_NP];
static float mhx_seg[MHS_K][5];
static int mhx_nseg;
#ifndef MHS_ANG
#define MHS_ANG 0.20       /* rad: max gradient-direction difference between linked pixels (~11 deg) */
#endif
static void mhx_detect(int img) {
    const int w = IMG_W >> 1, h = IMG_H >> 1;
    const uint8_t *I = pyr[img][1];
    memset(mhx_map, 0xff, sizeof mhx_map);
    int np = 0;
    for (int y = 2; y < h - 2 && np < MHS_NP; y += 2)
        for (int x = 2; x < w - 2 && np < MHS_NP; x += 2) {
            const uint8_t *q = I + y * w + x;
            int gx = (q[-w + 1] + 2 * q[1] + q[w + 1]) - (q[-w - 1] + 2 * q[-1] + q[w - 1]);
            int gy = (q[w - 1] + 2 * q[w] + q[w + 1]) - (q[-w - 1] + 2 * q[-w] + q[-w + 1]);
            if (abs(gx) + abs(gy) < MHS_G) continue;
            mhx_px[np] = (short)x; mhx_py[np] = (short)y; mhx_gx[np] = (short)gx; mhx_gy[np] = (short)gy; mhx_gn[np] = sqrtf((float)(gx * gx + gy * gy));
            mhx_map[(y >> 1) * 160 + (x >> 1)] = (short)np; np++;
        }
    mhx_nseg = 0;
    static unsigned char seen[MHS_NP]; memset(seen, 0, np);
    const float sa = sinf(MHS_ANG);
    for (int s0 = 0; s0 < np; s0++) {
        if (seen[s0]) continue;
        int sp = 0, nm = 0; mhx_stk[sp++] = (short)s0; seen[s0] = 1;
        const int gx0 = mhx_gx[s0], gy0 = mhx_gy[s0]; const float gn0 = mhx_gn[s0];
        while (sp > 0 && nm < 400) {
            int p = mhx_stk[--sp]; mhx_mem[nm++] = (short)p;
            int cxp = mhx_px[p] >> 1, cyp = mhx_py[p] >> 1;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                int xx = cxp + dx, yy = cyp + dy; if (xx < 0 || xx >= 160 || yy < 0 || yy >= 120) continue;
                int q = mhx_map[yy * 160 + xx]; if (q < 0 || seen[q]) continue;
                float cr = (float)(mhx_gx[p] * mhx_gy[q] - mhx_gy[p] * mhx_gx[q]);
                if (fabsf(cr) > sa * mhx_gn[p] * mhx_gn[q]) continue;                 /* neighbour direction */
                float c0 = (float)(gx0 * mhx_gy[q] - gy0 * mhx_gx[q]);
                if (fabsf(c0) > 2.0f * sa * gn0 * mhx_gn[q]) continue;               /* and vs the seed (no slow curving) */
                seen[q] = 1; mhx_stk[sp++] = (short)q;
            }
        }
        if (nm < 6) continue;
        double tx = 0, ty = 0, mx = 0, my = 0;
        for (int pass = 0; pass < 2; pass++) {   /* gradient-weighted PCA line fit, then reject far pixels and refit */
            double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0; int n = 0;
            for (int i = 0; i < nm; i++) { int p = mhx_mem[i]; if (p < 0) continue;
                if (pass == 1) { double d = fabs(-(mhx_px[p] - mx) * ty + (mhx_py[p] - my) * tx); if (d > 2.5) { mhx_mem[i] = -1; continue; } }
                double wt = mhx_gn[p]; sw += wt; sx += wt * mhx_px[p]; sy += wt * mhx_py[p]; sxx += wt * mhx_px[p] * mhx_px[p]; sxy += wt * mhx_px[p] * mhx_py[p]; syy += wt * mhx_py[p] * mhx_py[p]; n++; }
            if (n < 6) { nm = 0; break; }
            mx = sx / sw; my = sy / sw; double cxx = sxx / sw - mx * mx, cxy = sxy / sw - mx * my, cyy = syy / sw - my * my;
            double th = 0.5 * atan2(2 * cxy, cxx - cyy); tx = cos(th); ty = sin(th);
        }
        if (nm == 0) continue;
        double lo = 1e9, hi = -1e9, pe = 0; int n = 0;
        for (int i = 0; i < nm; i++) { int p = mhx_mem[i]; if (p < 0) continue; double t = (mhx_px[p] - mx) * tx + (mhx_py[p] - my) * ty, d = -(mhx_px[p] - mx) * ty + (mhx_py[p] - my) * tx; if (t < lo) lo = t; if (t > hi) hi = t; pe += d * d; n++; }
        double len = hi - lo;
        if (len < MHS_MINLEN || n < 0.3 * len / 2 || sqrt(pe / n) > 1.2 || mhx_nseg >= MHS_K) continue;
        double ax = mx + lo * tx, ay = my + lo * ty, bx = mx + hi * tx, by = my + hi * ty;
        float *s = mhx_seg[mhx_nseg++];
        s[0] = (float)((2 * ax - cx) / fx); s[1] = (float)((2 * ay - cy) / fy); s[2] = (float)((2 * bx - cx) / fx); s[3] = (float)((2 * by - cy) / fy); s[4] = (float)len;
    }
}
static void mhx_step(int img) {
    if (frame_no % MHS_EV != MHS_PH) return;
    mhx_detect(img);
#if MHS_DUMP
    fprintf(stderr, "SF %d %.4f\n", frame_no, f1_sf);
    fprintf(stderr, "L %d %d", frame_no, mhx_nseg);
    for (int i = 0; i < mhx_nseg; i++) fprintf(stderr, " %.5f %.5f %.5f %.5f %.1f", mhx_seg[i][0], mhx_seg[i][1], mhx_seg[i][2], mhx_seg[i][3], mhx_seg[i][4]);
    fprintf(stderr, "\n");
#endif
}
#endif
/* ===== end MHS ===== */
