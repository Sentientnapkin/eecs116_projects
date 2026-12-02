import sys
s=open(sys.argv[1]).read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep('static double Hx[2 * MAX_OBS * MAXD], rr[2 * MAX_OBS], Hf[2 * MAX_OBS * 3];','''static double Hx[2 * MAX_OBS * MAXD], rr[2 * MAX_OBS], Hf[2 * MAX_OBS * 3];
#ifndef OC_POST
#define OC_POST 0   /* 1: project the yaw (gravity-axis rotation) null direction out of the eliminated H0 rows (points, edges, lines); 2: also the 3 global translations */
#endif
#if OC_POST
static void oc_post(int row0, int k0, const int *nzc, int nnz) {
    const int nc = OC_POST >= 2 ? 4 : 1;
    double N[4][6 * MAX_OBS];
    for (int jj = 0; jj < nnz; jj += 6) {
        const Clone *cl = &clones[(nzc[jj] - CORE) / 6];
        N[0][jj] = cl->R[6]; N[0][jj + 1] = cl->R[7]; N[0][jj + 2] = cl->R[8]; N[0][jj + 3] = -cl->p[1]; N[0][jj + 4] = cl->p[0]; N[0][jj + 5] = 0;
        for (int t = 1; t < nc; t++) for (int q = 0; q < 6; q++) N[t][jj + q] = (q == 2 + t) ? 1.0 : 0.0;
    }
    double G[4][4], Gi[4][4];
    for (int a = 0; a < nc; a++) for (int b = 0; b < nc; b++) { double v = 0; for (int jj = 0; jj < nnz; jj++) v += N[a][jj] * N[b][jj]; G[a][b] = v; Gi[a][b] = (a == b); }
    for (int i = 0; i < nc; i++) {   /* Gauss-Jordan inverse of the small Gram matrix */
        double p = G[i][i]; if (fabs(p) < 1e-12) return;
        for (int j = 0; j < nc; j++) { G[i][j] /= p; Gi[i][j] /= p; }
        for (int r = 0; r < nc; r++) if (r != i) { double f = G[r][i]; for (int j = 0; j < nc; j++) { G[r][j] -= f * G[i][j]; Gi[r][j] -= f * Gi[i][j]; } }
    }
    for (int a = 0; a < k0; a++) {
        double *h = Hx + (row0 + a) * MAXD, c[4], w[4];
        for (int t = 0; t < nc; t++) { double v = 0; for (int jj = 0; jj < nnz; jj++) v += h[nzc[jj]] * N[t][jj]; c[t] = v; }
        for (int t = 0; t < nc; t++) { double v = 0; for (int u = 0; u < nc; u++) v += Gi[t][u] * c[u]; w[t] = v; }
        for (int jj = 0; jj < nnz; jj++) { double v = 0; for (int t = 0; t < nc; t++) v += w[t] * N[t][jj]; h[nzc[jj]] -= v; }
    }
}
#endif''')
rep('    const int k0 = m - NC;\n    const double *H0 = Hx + NC * MAXD, *r0 = rr + NC;','#if OC_POST\n    if (m - NC >= 1) oc_post(NC, m - NC, nzc, nnz);\n#endif\n    const int k0 = m - NC;\n    const double *H0 = Hx + NC * MAXD, *r0 = rr + NC;')
rep('    const int k0 = nr - NC;\n    const double *H0 = Hx + NC * MAXD, *r0 = rr + NC;','#if OC_POST\n    if (nr - NC >= 1) oc_post(NC, nr - NC, nzc, nnz);\n#endif\n    const int k0 = nr - NC;\n    const double *H0 = Hx + NC * MAXD, *r0 = rr + NC;')
rep('    int k0 = m - 3;\n    const double *H0 = Hx + 3 * MAXD, *r0 = rr + 3;','#if OC_POST\n    if (m - 3 >= 1) oc_post(3, m - 3, nzc, nnz);\n#endif\n    int k0 = m - 3;\n    const double *H0 = Hx + 3 * MAXD, *r0 = rr + 3;')
open(sys.argv[2],'w').write(s)
