"""add_rel2.py : one-off edit to tools/patch_dep.py (already applied, kept for the record). Relative mode: the depth frame of a
feature is the observing clone shared by the most valid features of the batch (ties -> newer), so the per-frame groups
are large; od_feat takes the depth-frame index ka (absolute mode keeps ka = 0, the oldest clone, as before)."""
p = 'tools/patch_dep.py'
s = open(p, newline='').read()


def R(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a[:70], s.count(a))
    s = s.replace(a, b)


R('static int od_feat(const Obs *o, const int *ci, double *dz, double *sd) {',
  'static int od_feat(const Obs *o, const int *ci, int ka, double *dz, double *sd) {')
R('od_pose(f, Rw[k], pw[k]); if (!k) f0 = f;', 'od_pose(f, Rw[k], pw[k]); if (k == ka) f0 = f;')
R('    double d[3] = {g[0] - pw[0][0], g[1] - pw[0][1], g[2] - pw[0][2]}, pc[3]; m3tvec(Rw[0], d, pc);\n    double dt = pc[2];',
  '    double d[3] = {g[0] - pw[ka][0], g[1] - pw[ka][1], g[2] - pw[ka][2]}, pc[3]; m3tvec(Rw[ka], d, pc);\n    double dt = pc[2];')
R('memcpy(&bx, &o->x[0], 8); memcpy(&by, &o->y[0], 8);', 'memcpy(&bx, &o->x[ka], 8); memcpy(&by, &o->y[ka], 8);')
R('od_mix((unsigned long long)clones[ci[0]].id + 7)', 'od_mix((unsigned long long)clones[ci[ka]].id + 7)')
R('int od_row = od_feat(&o, ci, &od_dz, &od_sd);', 'int od_row = od_feat(&o, ci, 0, &od_dz, &od_sd);')
# pre-pass: two passes (count observing clones over the batch's triangulated point features, then pick the depth frame)
R('''static double od_hb[MAX_ROWS], od_bq[MAX_BATCH], od_blz[MAX_BATCH]; static int od_hg[MAX_ROWS], od_bok[MAX_BATCH], od_bgid[MAX_BATCH];''',
  '''static double od_hb[MAX_ROWS], od_bq[MAX_BATCH], od_blz[MAX_BATCH]; static int od_hg[MAX_ROWS], od_bok[MAX_BATCH], od_bgid[MAX_BATCH], od_bk[MAX_BATCH];
static long od_ndg, od_nsmall;
static int od_mko(const Obs *oi, Obs *o, int *ci) { /* the in-window observations, exactly as feature_rows builds them */
#if EDGE
    if (oi->edge) return 0;
#endif
    o->n = 0;
    for (int k = 0; k < oi->n; k++) { int c = clone_index(oi->cid[k]); if (c < 0) continue; ci[o->n] = c; o->cid[o->n] = oi->cid[k]; o->x[o->n] = oi->x[k]; o->y[o->n] = oi->y[k]; o->n++; }
    return o->n >= min_obs;
}''')
R('''    for (int b = 0; b < nbatch; b++) {
        od_bok[b] = 0;
        const Obs *oi = &batch[b];
#if EDGE
        if (oi->edge) continue;
#endif
        Obs o = {0}; int ci[MAX_OBS];
        for (int k = 0; k < oi->n; k++) { int c = clone_index(oi->cid[k]); if (c < 0) continue; ci[o.n] = c; o.cid[o.n] = oi->cid[k]; o.x[o.n] = oi->x[k]; o.y[o.n] = oi->y[k]; o.n++; }
        if (o.n < min_obs) continue;
        double pf[3], dz, sd; if (!triangulate(&o, ci, pf) || !od_feat(&o, ci, &dz, &sd)) continue;
        const Clone *c = &clones[ci[0]]; double Rwc[9], pwc[3], dpt[3], pc[3];
        camera_pose(c, Rwc, pwc); for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i]; m3tvec(Rwc, dpt, pc);
        if (pc[2] < 0.05) continue;
        od_blz[b] = log(dz); od_bq[b] = od_blz[b] - log(pc[2]); od_bgid[b] = c->id; od_bok[b] = 1;
    }''', '''    static int cnt[MAX_CLONES + 1]; static double bpf[MAX_BATCH][3];
    for (int c = 0; c <= MAX_CLONES; c++) cnt[c] = 0;
    for (int b = 0; b < nbatch; b++) {
        od_bok[b] = 0;
        Obs o = {0}; int ci[MAX_OBS];
        if (!od_mko(&batch[b], &o, ci) || !triangulate(&o, ci, bpf[b])) continue;
        od_bok[b] = 1; for (int k = 0; k < o.n; k++) cnt[ci[k]]++;
    }
    for (int b = 0; b < nbatch; b++) {
        if (!od_bok[b]) continue;
        od_bok[b] = 0;
        Obs o = {0}; int ci[MAX_OBS]; od_mko(&batch[b], &o, ci);
        int ka = 0; for (int k = 1; k < o.n; k++) if (cnt[ci[k]] >= cnt[ci[ka]]) ka = k;
        double dz, sd; if (!od_feat(&o, ci, ka, &dz, &sd)) continue;
        const Clone *c = &clones[ci[ka]]; double Rwc[9], pwc[3], dpt[3], pc[3]; const double *pf = bpf[b];
        camera_pose(c, Rwc, pwc); for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i]; m3tvec(Rwc, dpt, pc);
        if (pc[2] < 0.05) continue;
        od_blz[b] = log(dz); od_bq[b] = od_blz[b] - log(pc[2]); od_bgid[b] = c->id; od_bk[b] = ka; od_bok[b] = 1;
    }''')
R('if (fabs(od_bq[mem[k]] - med) > ODEP_DGATE) od_bok[mem[k]] = 0; else good++; }',
  'if (fabs(od_bq[mem[k]] - med) > ODEP_DGATE) { od_bok[mem[k]] = 0; od_ndg++; } else good++; }')
R('if (good < ODEP_NMIN) for (int k = 0; k < n; k++) od_bok[mem[k]] = 0;',
  'if (good < ODEP_NMIN) { for (int k = 0; k < n; k++) od_bok[mem[k]] = 0; od_nsmall += good; }')
# depth row on the chosen frame
R('''    int od_hasd = od_bok[g_cur_b]; double hbv[2 * MAX_OBS + OD_XR];
    for (int i = 0; i < m; i++) hbv[i] = 0;
    if (od_hasd) {
        const Clone *c = &clones[ci[0]];''', '''    int od_hasd = od_bok[g_cur_b], od_ka = od_bk[g_cur_b]; double hbv[2 * MAX_OBS + OD_XR];
    for (int i = 0; i < m; i++) hbv[i] = 0;
    if (od_hasd) {
        const Clone *c = &clones[ci[od_ka]];''')
R('''            memset(Hx + m * MAXD, 0, MAXD * sizeof(double));
            int off = CORE + 6 * ci[0];
            rr[m] = w * (od_blz[g_cur_b] - log(pc[2])); hbv[m] = w;''', '''            memset(Hx + m * MAXD, 0, MAXD * sizeof(double));
            int off = CORE + 6 * ci[od_ka];
            rr[m] = w * (od_blz[g_cur_b] - log(pc[2])); hbv[m] = w;''')
# counters: the stderr line is in TOP (before od_ndg exists), so print them from od_elim's caller side instead
R('''        nrows--; od_elimd++;
    }
    return nrows;''', '''        nrows--; od_elimd++;
    }
    if (od_steps % 300 == 0 && od_steps != od_lastp) { od_lastp = od_steps; fprintf(stderr, "ODEPREL dgate %ld small %ld\\n", od_ndg, od_nsmall); }
    return nrows;''')
R('static long od_ndg, od_nsmall;', 'static long od_ndg, od_nsmall, od_lastp;')
open(p, 'w', newline='').write(s)
print('ok')
