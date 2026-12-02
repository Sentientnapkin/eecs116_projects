"""patch tav.c -> tav_log.c : SF_LOG=1 per-track stats dump (stderr 'TRK' lines). SF_LOG=0 default => unchanged."""
s=open('../server_twin/srcs/tav.c').read()
sf_decl='#ifndef SF_LOG\n#define SF_LOG 0\n#endif\n#if SF_LOG\nstatic int sf_cfr[4096];\nstatic const double *g_dx;\n#endif\n'
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(a,s.count(a)); s=s.replace(a,b)
rep('static int triangulate(const Obs *o, const int *ci, double *pf) {',
'''#ifndef SF_LOG
#define SF_LOG 0
#endif
#if SF_LOG
static double sf_leig, sf_lratio;
static void sf_log(const Obs *o, const int *ci, const double *pf, int acc, double nis, double hw, const double *H0, int k0, const int *nzc, int nnz) {
    if (g_dx) return;
    double rms = fc_trirms(o, ci, pf) * fx, h2 = 0, dr[2][3], dep[2], par;
    for (int a = 0; a < k0; a++) for (int q = 0; q < nnz; q++) h2 += H0[a * MAXD + nzc[q]] * H0[a * MAXD + nzc[q]];
    for (int e = 0; e < 2; e++) { int k = e ? o->n - 1 : 0; double Rwc[9], pwc[3], u[3] = {o->x[k], o->y[k], 1.0}, d[3], dp[3], pc[3];
        camera_pose(&clones[ci[k]], Rwc, pwc); m3vec(Rwc, u, d); double n = sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]); for (int i = 0; i < 3; i++) dr[e][i] = d[i] / n;
        for (int i = 0; i < 3; i++) dp[i] = pf[i] - pwc[i]; m3tvec(Rwc, dp, pc); dep[e] = pc[2]; }
    double cs = dr[0][0]*dr[1][0] + dr[0][1]*dr[1][1] + dr[0][2]*dr[1][2]; if (cs > 1) cs = 1; par = acos(cs) * 57.29578;
    fprintf(stderr, "TRK %d %d %d %.3f %.3f %.3f %.2f %.2f %.3e %.3e %.3e %.3f |", frame_no, o->n, acc, nis, rms, par, dep[0], dep[1], sf_leig, sf_lratio, h2, hw);
    for (int k = 0; k < o->n; k++) fprintf(stderr, " %d %.5f %.5f", sf_cfr[o->cid[k] & 4095], o->x[k], o->y[k]);
    fprintf(stderr, "\\n");
}
#endif
static int triangulate(const Obs *o, const int *ci, double *pf) {''')
rep('    if (lmin < tri_min_eig * lmax) return 0;\n    if (!solve3(A, b, pf)) return 0;',
    '#if SF_LOG\n    sf_leig = lmin; sf_lratio = lmin / (lmax > 0 ? lmax : 1);\n#endif\n    if (lmin < tri_min_eig * lmax) return 0;\n    if (!solve3(A, b, pf)) return 0;')
rep('static void camera_pose(const Clone *c', 'XX',0) if False else None
rep('    clones[nclones].id = clone_counter++;\n','    clones[nclones].id = clone_counter++;\n#if SF_LOG\n    sf_cfr[clones[nclones].id & 4095] = frame_no;\n#endif\n')
# static declared before fc_trirms? sf_log defined before triangulate but after fc_trirms -> fine
rep('    if (m2 > gq) { if (INV_HUBER > 0 && m2 < INV_HUBER * gq) hw = sqrt(gq / m2); else { tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; } }',
    '    if (m2 > gq) { if (INV_HUBER > 0 && m2 < INV_HUBER * gq) hw = sqrt(gq / m2); else {\n#if SF_LOG\n        sf_log(&o, ci, pf, 0, m2 / gq, fc_hw, H0, k0, nzc, nnz);\n#endif\n        tc_gate++; if (GATE2) gflag[g_cur_b] = 0; return 0; } }')
rep('    if (GATE2) gflag[g_cur_b] = 1;\n    }\n#if FC_RMAX_ON == 3\n    hw *= fc_hw;',
    '    if (GATE2) gflag[g_cur_b] = 1;\n#if SF_LOG\n    sf_log(&o, ci, pf, 1, m2 / gq, fc_hw, H0, k0, nzc, nnz);\n#endif\n    }\n#if FC_RMAX_ON == 3\n    hw *= fc_hw;')
rep('static void add_clone(void) {', sf_decl+'static void add_clone(void) {')
open('tav_log.c','w').write(s)
