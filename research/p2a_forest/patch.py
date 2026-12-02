import re
s=open('/data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest/base.c').read()
EP=r'''
#ifndef EP_ON
#define EP_ON 0         /* p2a: gyro-aided 2-pt RANSAC (epipolar, dominant translation direction) on batch features before MSCKF rows */
#endif
#ifndef EP_PX
#define EP_PX 1.5       /* epipolar residual threshold (px) */
#endif
#ifndef EP_LAG
#define EP_LAG 2        /* second observation = EP_LAG obs before the last (clamped) */
#endif
#ifndef EP_MINN
#define EP_MINN 8       /* min features sharing a clone pair for RANSAC */
#endif
#ifndef EP_FRAC
#define EP_FRAC 0.5     /* min inlier fraction to accept the model (else nobody is rejected) */
#endif
#ifndef EP_IT
#define EP_IT 24
#endif
#ifndef EP_MINB
#define EP_MINB 0.0     /* min mean |n| (rad-ish, baseline/parallax proxy) of group to trust the model */
#endif
#if EP_ON
static unsigned char ep_rej[MAX_BATCH]; static int ep_nrej, ep_ngrp;
static void ep_filter(const Obs *batch, int nb) {
    static int ca[MAX_BATCH], cb[MAX_BATCH]; static double nv[MAX_BATCH][3], nn[MAX_BATCH]; static char done[MAX_BATCH];
    memset(ep_rej, 0, nb); memset(done, 0, nb);
    double Rw[MAX_CLONES + 1][9], pw[3];
    int have[MAX_CLONES + 1] = {0};
    for (int b = 0; b < nb; b++) {
        const Obs *o = &batch[b]; ca[b] = cb[b] = -1;
        if (o->n < 3) continue;
        int kb = o->n - 1, ka = kb - EP_LAG; if (ka < 0) ka = 0;
        int ia = clone_index(o->cid[ka]), ib = clone_index(o->cid[kb]);
        if (ia < 0 || ib < 0 || ia == ib) continue;
        if (!have[ia]) { camera_pose(&clones[ia], Rw[ia], pw); have[ia] = 1; }
        if (!have[ib]) { camera_pose(&clones[ib], Rw[ib], pw); have[ib] = 1; }
        double f1[3] = {o->x[ka], o->y[ka], 1}, f2[3] = {o->x[kb], o->y[kb], 1}, g[3];
        /* f2 expressed in camera-a frame: Rwc_a^T Rwc_b f2 */
        double t1[3]; m3vec(Rw[ib], f2, t1); m3tvec(Rw[ia], t1, g);
        nv[b][0] = g[1] * f1[2] - g[2] * f1[1]; nv[b][1] = g[2] * f1[0] - g[0] * f1[2]; nv[b][2] = g[0] * f1[1] - g[1] * f1[0];
        double nf1 = sqrt(f1[0] * f1[0] + f1[1] * f1[1] + 1), ng = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        nn[b] = 1.0 / (nf1 * ng); ca[b] = ia; cb[b] = ib;
    }
    for (int b0 = 0; b0 < nb; b0++) {
        if (done[b0] || ca[b0] < 0) continue;
        int idx[MAX_BATCH], m = 0;
        for (int b = b0; b < nb; b++) if (!done[b] && ca[b] == ca[b0] && cb[b] == cb[b0]) { idx[m++] = b; done[b] = 1; }
        if (m < EP_MINN) continue;
        ep_ngrp++;
        double best_t[3] = {0, 0, 0}; int best_in = -1; unsigned lcg = 12345u + 7u * m;
        for (int it = 0; it < EP_IT; it++) {
            lcg = lcg * 1664525u + 1013904223u; int i = idx[(lcg >> 8) % m];
            lcg = lcg * 1664525u + 1013904223u; int j = idx[(lcg >> 8) % m];
            if (i == j) continue;
            double t[3] = {nv[i][1] * nv[j][2] - nv[i][2] * nv[j][1], nv[i][2] * nv[j][0] - nv[i][0] * nv[j][2], nv[i][0] * nv[j][1] - nv[i][1] * nv[j][0]};
            double tn = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
            if (tn < 1e-12) continue;
            for (int c = 0; c < 3; c++) t[c] /= tn;
            int cnt = 0;
            for (int q = 0; q < m; q++) { int b = idx[q]; double e = fabs(t[0] * nv[b][0] + t[1] * nv[b][1] + t[2] * nv[b][2]) * nn[b] * fx; if (e < EP_PX) cnt++; }
            if (cnt > best_in) { best_in = cnt; memcpy(best_t, t, sizeof t); }
        }
        if (best_in < EP_FRAC * m) continue;
        double mb = 0; for (int q = 0; q < m; q++) { int b = idx[q]; mb += sqrt(nv[b][0] * nv[b][0] + nv[b][1] * nv[b][1] + nv[b][2] * nv[b][2]) * nn[b] * fx; }
        if (mb / m < EP_MINB) continue;
        for (int q = 0; q < m; q++) { int b = idx[q]; double e = fabs(best_t[0] * nv[b][0] + best_t[1] * nv[b][1] + best_t[2] * nv[b][2]) * nn[b] * fx; if (e >= EP_PX) { ep_rej[b] = 1; ep_nrej++; } }
    }
}
#endif
'''
a=s.index('static int build_rows(Obs *batch, int nbatch) {')
# insert helper before the comment line preceding build_rows ("/* one EKF update for a batch")
c=s.rfind('/* one EKF update for a batch of features',0,a)
s=s[:c]+EP+s[c:]
s=s.replace('''    for (int b = 0; b < nbatch; b++) { g_cur_b = b; if (!g_dx) gflag[b] = 0; feature_rows(&batch[b], &nrows); }''','''#if EP_ON
    if (!g_dx) ep_filter(batch, nbatch);
#endif
    for (int b = 0; b < nbatch; b++) { g_cur_b = b; if (!g_dx) gflag[b] = 0;
#if EP_ON
        if (ep_rej[b]) continue;
#endif
        feature_rows(&batch[b], &nrows); }''',1)
s=s.replace('if (!fire && live < LV_PLIVE &&','if (!fire && (live < LV_PLIVE || LV_PUX) &&',1)
s=s.replace('#ifndef LV_PLIVE','#ifndef LV_PU\n#define LV_PU 0             /* p2a: fire also when accepted features in the last TC_UWIN frames < LV_PU */\n#endif\n#define LV_PUX (LV_PU > 0 && u < LV_PU)\n#ifndef LV_PLIVE',1)
open('/data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest/solution.c','w').write(s)
# ---- guardrails
s=open('/data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest/solution.c').read()
G='''
#ifndef GR_ON
#define GR_ON 0         /* p2a: low-observability guardrail: cap the MSCKF velocity/rotation correction per update when the batch is weak */
#endif
#ifndef GR_NB
#define GR_NB 5         /* weak if fewer than this many features in the batch ... */
#endif
#ifndef GR_NC
#define GR_NC 0         /* ... or fewer than this many clones (startup window filling) */
#endif
#ifndef GR_V
#define GR_V 0.10       /* m/s cap on |dv| per weak update */
#endif
#ifndef GR_R
#define GR_R 0.010      /* rad cap on |dtheta| per weak update */
#endif
#if GR_ON
static int g_guard;
#endif
'''
s=s.replace('static void inject(const double *dx) {',G+'static void inject(const double *dx_in) {\n    double dxg[MAXD]; const double *dx = dx_in;\n#if GR_ON\n    if (g_guard) { double nv = sqrt(dx[V]*dx[V]+dx[V+1]*dx[V+1]+dx[V+2]*dx[V+2]), nr = sqrt(dx[TH]*dx[TH]+dx[TH+1]*dx[TH+1]+dx[TH+2]*dx[TH+2]);\n        double f = 1.0; if (nv > GR_V) f = GR_V / nv; if (nr > GR_R && GR_R / nr < f) f = GR_R / nr;\n        if (f < 1.0) { for (int i = 0; i < D; i++) dxg[i] = dx_in[i]; for (int i = 0; i < 3; i++) { dxg[V+i] *= f; dxg[TH+i] *= f; } dx = dxg; } }\n#endif\n',1)
n=s.count('static void msckf_update(Obs *batch, int nbatch) {')
s=s.replace('static void msckf_update(Obs *batch, int nbatch) {','static void msckf_update_i(Obs *batch, int nbatch) {')
w='''static void msckf_update(Obs *batch, int nbatch) {
#if GR_ON
    g_guard = nbatch < GR_NB || nclones < GR_NC;
#endif
    msckf_update_i(batch, nbatch);
#if GR_ON
    g_guard = 0;
#endif
}
'''
i=s.index('/* =====',s.rindex('static void msckf_update_i'))
s=s[:i]+w+'\n'+s[i:]
open('/data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest/solution.c','w').write(s)
print(n)
