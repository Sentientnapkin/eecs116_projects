/* ===== F2 point-on-plane constraints (switch PL, default 0). Online Manhattan-with-gravity plane detection (vertical walls + horizontal
   floor/ceiling) by staggered RANSAC on recent triangulated points; a point assigned to a plane adds one row n.pf=d (Hx=0, Hf=n) to its
   MSCKF feature block, plane treated as a stochastic constraint (sigma grows with plane age). ===== */
#ifndef PL
#define PL 0
#endif
#if PL
#ifndef PL_N
#define PL_N 256          /* recent-point ring */
#endif
#ifndef PL_HYP
#define PL_HYP 8          /* RANSAC hypotheses per frame */
#endif
#ifndef PL_RH
#define PL_RH 48          /* hypotheses per round */
#endif
#ifndef PL_THR
#define PL_THR 0.05       /* inlier band (m) */
#endif
#ifndef PL_ASG
#define PL_ASG 0.06       /* assign band */
#endif
#ifndef PL_MININ
#define PL_MININ 30
#endif
#ifndef PL_WMININ
#define PL_WMININ 40      /* wall confidence needed before any plane (incl. floor) is used */
#endif
#ifndef PL_EXT
#define PL_EXT 1.2
#endif
#ifndef PL_SIG
#define PL_SIG 0.08       /* base constraint sigma (m) */
#endif
#ifndef PL_DRIFT
#define PL_DRIFT 0.002    /* sigma growth per frame of plane age (m) */
#endif
#ifndef PL_LIFE
#define PL_LIFE 900
#endif
#ifndef PL_MAXP
#define PL_MAXP 6
#endif
#ifndef PL_MINOBS
#define PL_MINOBS 4
#endif
#ifndef PL_FLOOR
#define PL_FLOOR 1
#endif
static double pl_b[PL_N][3]; static int pl_nb, pl_hd;
static double pl_n[PL_MAXP][3], pl_d[PL_MAXP]; static int pl_inl[PL_MAXP], pl_born[PL_MAXP], pl_wall[PL_MAXP], pl_np, pl_frame;
static unsigned pl_rs = 2463534242u;
static int pl_nhyp; static double pl_cn[3], pl_cd; static int pl_cinl, pl_cwall;
static unsigned pl_rnd(void) { pl_rs ^= pl_rs << 13; pl_rs ^= pl_rs >> 17; pl_rs ^= pl_rs << 5; return pl_rs; }
static int pl_free(const double *p) { for (int i = 0; i < pl_np; i++) if (fabs(pl_n[i][0] * p[0] + pl_n[i][1] * p[1] + pl_n[i][2] * p[2] - pl_d[i]) < PL_THR) return 0; return 1; }
static void pl_add_pt(const double *p) { memcpy(pl_b[pl_hd], p, 3 * sizeof(double)); pl_hd = (pl_hd + 1) % PL_N; if (pl_nb < PL_N) pl_nb++; }
static void pl_finish(void) {
    if (pl_cinl >= PL_MININ) {
        double n[3], d; int inl = 0;
        if (pl_cwall) { /* total-LS refit on inliers in xy */
            double mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0, lo = 1e9, hi = -1e9;
            for (int pass = 0; pass < 2; pass++) {
                mx = my = sxx = sxy = syy = 0; inl = 0;
                for (int i = 0; i < pl_nb; i++) { const double *p = pl_b[i]; if (fabs(pl_cn[0] * p[0] + pl_cn[1] * p[1] - pl_cd) < PL_THR) { mx += p[0]; my += p[1]; inl++; } }
                if (inl < 3) return;
                mx /= inl; my /= inl;
                for (int i = 0; i < pl_nb; i++) { const double *p = pl_b[i]; if (fabs(pl_cn[0] * p[0] + pl_cn[1] * p[1] - pl_cd) < PL_THR) { double a = p[0] - mx, b = p[1] - my; sxx += a * a; sxy += a * b; syy += b * b; } }
                double th = 0.5 * atan2(2 * sxy, sxx - syy); /* major axis angle; normal is perpendicular */
                pl_cn[0] = -sin(th); pl_cn[1] = cos(th); pl_cd = pl_cn[0] * mx + pl_cn[1] * my;
            }
            for (int i = 0; i < pl_nb; i++) { const double *p = pl_b[i]; if (fabs(pl_cn[0] * p[0] + pl_cn[1] * p[1] - pl_cd) < PL_THR) { double t = -pl_cn[1] * p[0] + pl_cn[0] * p[1]; if (t < lo) lo = t; if (t > hi) hi = t; } }
            if (hi - lo < PL_EXT) return;
            n[0] = pl_cn[0]; n[1] = pl_cn[1]; n[2] = 0; d = pl_cd;
        } else {
            double s = 0; inl = 0;
            for (int i = 0; i < pl_nb; i++) if (fabs(pl_b[i][2] - pl_cd) < PL_THR) { s += pl_b[i][2]; inl++; }
            if (inl < PL_MININ) return;
            n[0] = n[1] = 0; n[2] = 1; d = s / inl;
        }
        int slot = -1;
        for (int i = 0; i < pl_np; i++) { double dot = n[0] * pl_n[i][0] + n[1] * pl_n[i][1] + n[2] * pl_n[i][2], dd = (dot > 0 ? d : -d) - pl_d[i] * (dot > 0 ? 1 : -1);
            (void)dd; if (fabs(dot) > 0.995 && fabs((dot > 0 ? d : -d) - (dot > 0 ? pl_d[i] : -pl_d[i])) < 0.1) { slot = i; if (dot < 0) { n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2]; d = -d; } break; } }
        if (slot < 0) { if (pl_np < PL_MAXP) slot = pl_np++; else { int o = 0; for (int i = 1; i < pl_np; i++) if (pl_born[i] < pl_born[o]) o = i; slot = o; } }
        memcpy(pl_n[slot], n, sizeof n); pl_d[slot] = d; pl_inl[slot] = inl; pl_born[slot] = pl_frame; pl_wall[slot] = pl_cwall;
    }
    pl_cinl = 0; pl_nhyp = 0;
}
static void pl_step(void) {
    pl_frame++;
    for (int i = 0; i < pl_np;) if (pl_frame - pl_born[i] > PL_LIFE) { pl_np--; memcpy(pl_n[i], pl_n[pl_np], sizeof pl_n[0]); pl_d[i] = pl_d[pl_np]; pl_inl[i] = pl_inl[pl_np]; pl_born[i] = pl_born[pl_np]; pl_wall[i] = pl_wall[pl_np]; } else i++;
    if (pl_nb < 60) return;
    for (int h = 0; h < PL_HYP; h++) {
        double n[3] = {0, 0, 0}, d; int wall = 1;
        const double *a = pl_b[pl_rnd() % pl_nb];
        if (!pl_free(a)) { pl_nhyp++; continue; }
        if (PL_FLOOR && (pl_rnd() & 3) == 0) { wall = 0; n[2] = 1; d = a[2]; }
        else { const double *b = pl_b[pl_rnd() % pl_nb]; double dx = b[0] - a[0], dy = b[1] - a[1], L = sqrt(dx * dx + dy * dy);
               if (L < 0.6 || !pl_free(b)) { pl_nhyp++; continue; }
               n[0] = -dy / L; n[1] = dx / L; d = n[0] * a[0] + n[1] * a[1]; }
        int c = 0;
        for (int i = 0; i < pl_nb; i++) { const double *p = pl_b[i]; if (fabs(n[0] * p[0] + n[1] * p[1] + n[2] * p[2] - d) < PL_THR) c++; }
        if (c > pl_cinl) { pl_cinl = c; memcpy(pl_cn, n, sizeof n); pl_cd = d; pl_cwall = wall; }
        pl_nhyp++;
    }
    if (pl_nhyp >= PL_RH) pl_finish();
}
/* returns plane index for point p or -1; requires wall confidence */
static int pl_assign(const double *p) {
    int wallok = 0, best = -1; double bd = PL_ASG;
    for (int i = 0; i < pl_np; i++) if (pl_wall[i] && pl_inl[i] >= PL_WMININ) wallok = 1;
    if (!wallok) return -1;
    for (int i = 0; i < pl_np; i++) { if (pl_inl[i] < PL_MININ) continue; double r = fabs(pl_n[i][0] * p[0] + pl_n[i][1] * p[1] + pl_n[i][2] * p[2] - pl_d[i]); if (r < bd) { bd = r; best = i; } }
    return best;
}
#endif
