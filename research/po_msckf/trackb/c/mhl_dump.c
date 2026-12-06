/* ===== MHL: line-segment Manhattan compass (dump part) ===== */
#ifndef MHL
#define MHL 0
#endif
#ifndef MHL_DUMP
#define MHL_DUMP 0
#endif
#if MHL
static void mhl_dump(void) {
    if (frame_no % 2) return;
    int n = 0; static float seg[EDGE_N][5];
    for (int i = 0; i < EDGE_N; i++) {
        const LineT *L = &lines[i];
        if (!L->alive) continue;
        int a, b; double tx, ty, ext;
        if (!lgeom(L, &a, &b, &tx, &ty, &ext)) continue;
        if (ext < 12) continue;
        double mx = 0, my = 0; int na = 0;
        for (int k = 0; k < EDGE_LS; k++) if (L->sal[k]) { mx += L->x[k]; my += L->y[k]; na++; }
        mx /= na; my /= na;
        double ax = mx - 0.5 * ext * tx, ay = my - 0.5 * ext * ty, bx = mx + 0.5 * ext * tx, by = my + 0.5 * ext * ty;
        seg[n][0] = (float)((ax - cx) / fx); seg[n][1] = (float)((ay - cy) / fy); seg[n][2] = (float)((bx - cx) / fx); seg[n][3] = (float)((by - cy) / fy); seg[n][4] = (float)ext; n++;
    }
    fprintf(stderr, "L %d %d", frame_no, n);
    for (int i = 0; i < n; i++) fprintf(stderr, " %.5f %.5f %.5f %.5f %.1f", seg[i][0], seg[i][1], seg[i][2], seg[i][3], seg[i][4]);
    fprintf(stderr, "\n");
}
static void mhl_step(void) {
#if MHL_DUMP
    mhl_dump();
#endif
}
#endif
/* ===== end MHL ===== */
