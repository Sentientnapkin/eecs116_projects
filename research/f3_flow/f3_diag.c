/* ===== F3 depth-free epipolar diagnostics (v0; offline, uses oracle GT table) ===== */
#if F3_DIAG
#define F3_MAXD 256
static Obs f3_dr[F3_MAXD]; static int f3_ndr;
static void f3_drop(const Obs *o) { if (o->n == 2 && f3_ndr < F3_MAXD) f3_dr[f3_ndr++] = *o; }
static void f3_unit(double *v) { double n = sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); if (n > 0) { v[0]/=n; v[1]/=n; v[2]/=n; } }
static double f3_ang(const double *a, const double *b) { double aa[3]={a[0],a[1],a[2]}, bb[3]={b[0],b[1],b[2]}; f3_unit(aa); f3_unit(bb);
    double d = aa[0]*bb[0]+aa[1]*bb[1]+aa[2]*bb[2]; if (d>1) d=1; if (d<-1) d=-1; return acos(d)*57.29578; }
/* epipolar direction from rows (ua,ub unit world rays); returns n used, t = unit direction (sign from tref), sig = angular sigma of worst axis (deg), eig info */
static int f3_epi(int n, double (*ua)[3], double (*ub)[3], const double *tref, double *t, double *sig) {
    double th[3] = {tref[0], tref[1], tref[2]}; f3_unit(th);
    int used = 0; double A[9];
    for (int pass = 0; pass < 3; pass++) {
        memset(A, 0, sizeof A); used = 0;
        for (int i = 0; i < n; i++) {
            double nn[3] = {ua[i][1]*ub[i][2]-ua[i][2]*ub[i][1], ua[i][2]*ub[i][0]-ua[i][0]*ub[i][2], ua[i][0]*ub[i][1]-ua[i][1]*ub[i][0]};
            double ta[3] = {th[1]*ua[i][2]-th[2]*ua[i][1], th[2]*ua[i][0]-th[0]*ua[i][2], th[0]*ua[i][1]-th[1]*ua[i][0]};
            double tb[3] = {th[1]*ub[i][2]-th[2]*ub[i][1], th[2]*ub[i][0]-th[0]*ub[i][2], th[0]*ub[i][1]-th[1]*ub[i][0]};
            double var = ta[0]*ta[0]+ta[1]*ta[1]+ta[2]*ta[2] + tb[0]*tb[0]+tb[1]*tb[1]+tb[2]*tb[2]; if (var < 1e-6) continue;
            double r = nn[0]*th[0]+nn[1]*th[1]+nn[2]*th[2];
            if (pass > 0 && r*r/var > 9.0 * (1.5/fx)*(1.5/fx)) continue; /* 3 sigma, sigma ~1.5 px */
            double w = 1.0 / var; used++;
            for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) A[3*a+b] += w * nn[a] * nn[b];
        }
        if (used < 4) return used;
        /* smallest eigenvector via inverse power iteration with shift */
        double B[9]; memcpy(B, A, sizeof B); for (int a = 0; a < 3; a++) B[4*a] += 1e-9 * (A[0]+A[4]+A[8]) + 1e-18;
        double v[3] = {th[0], th[1], th[2]};
        for (int it = 0; it < 8; it++) { double x[3]; if (!solve3(B, v, x)) break; f3_unit(x); v[0]=x[0]; v[1]=x[1]; v[2]=x[2]; }
        if (v[0]*tref[0]+v[1]*tref[1]+v[2]*tref[2] < 0) { v[0]=-v[0]; v[1]=-v[1]; v[2]=-v[2]; }
        th[0]=v[0]; th[1]=v[1]; th[2]=v[2];
    }
    /* info in plane perpendicular to th: eigenvalues of A restricted; use trace-based worst axis */
    double e1[3], e2[3]; { double s[3] = {1,0,0}; if (fabs(th[0]) > 0.9) { s[0]=0; s[1]=1; }
        e1[0]=th[1]*s[2]-th[2]*s[1]; e1[1]=th[2]*s[0]-th[0]*s[2]; e1[2]=th[0]*s[1]-th[1]*s[0]; f3_unit(e1);
        e2[0]=th[1]*e1[2]-th[2]*e1[1]; e2[1]=th[2]*e1[0]-th[0]*e1[2]; e2[2]=th[0]*e1[1]-th[1]*e1[0]; }
    double M[4]; double Ae1[3], Ae2[3]; m3vec(A, e1, Ae1); m3vec(A, e2, Ae2);
    M[0]=e1[0]*Ae1[0]+e1[1]*Ae1[1]+e1[2]*Ae1[2]; M[1]=e1[0]*Ae2[0]+e1[1]*Ae2[1]+e1[2]*Ae2[2]; M[3]=e2[0]*Ae2[0]+e2[1]*Ae2[1]+e2[2]*Ae2[2]; M[2]=M[1];
    double tr = M[0]+M[3], det = M[0]*M[3]-M[1]*M[1], lm = tr/2 - sqrt(fmax(tr*tr/4 - det, 0));
    double s0 = PIXEL_STD / fx; *sig = lm > 1e-12 ? s0 / sqrt(lm) * 57.29578 : 90.0;
    t[0]=th[0]; t[1]=th[1]; t[2]=th[2]; return used;
}
static void f3_pair(const Obs *os, int no, int ia, int ib, int cida, int cidb, double *res /*3: ang, sig, n*/, const double *Ra, const double *pa, const double *Rb, const double *pb, const double *tref, double *tout, int sel) {
    double (*ua)[3] = malloc(sizeof(double[3]) * no), (*ub)[3] = malloc(sizeof(double[3]) * no); int n = 0;
    for (int i = 0; i < no; i++) {
        int ka = -1, kb = -1; for (int k = 0; k < os[i].n; k++) { if (os[i].cid[k] == cida) ka = k; if (os[i].cid[k] == cidb) kb = k; }
        if (ka < 0 || kb < 0) continue;
        double ba[3] = {os[i].x[ka], os[i].y[ka], 1}, bb[3] = {os[i].x[kb], os[i].y[kb], 1}; f3_unit(ba); f3_unit(bb);
        m3vec(Ra, ba, ua[n]); m3vec(Rb, bb, ub[n]); n++;
    }
    double t[3] = {0}, sig = 90; int used = f3_epi(n, ua, ub, tref, t, &sig);
    res[0] = used >= 4 ? f3_ang(t, tref) : -1; res[1] = sig; res[2] = used; if (tout) memcpy(tout, t, sizeof t);
    free(ua); free(ub); (void)ia; (void)ib; (void)sel;
}
static void f3_diag(void) {
    if (or_i < 0 || nclones < 3) { f3_ndr = 0; return; }
    int ib = nclones - 1, ia = nclones - 2;
    const Clone *a = &clones[ia], *b = &clones[ib];
    double Ra[9], pa[3], Rb[9], pb[3]; camera_pose(a, Ra, pa); camera_pose(b, Rb, pb);
    double Rga[9], pga[3], Rgb[9], pgb[3], Rgca[9], Rgcb[9], pca[3], pcb[3], tmp[3];
    or_gt(or_cfr[a->id & 1023], Rga, pga, 0); or_gt(or_cfr[b->id & 1023], Rgb, pgb, 0);
    m3mul(Rga, R_bc, Rgca); m3vec(Rga, p_bc, tmp); for (int i = 0; i < 3; i++) pca[i] = pga[i] + tmp[i];
    m3mul(Rgb, R_bc, Rgcb); m3vec(Rgb, p_bc, tmp); for (int i = 0; i < 3; i++) pcb[i] = pgb[i] + tmp[i];
    double tg[3] = {pcb[0]-pca[0], pcb[1]-pca[1], pcb[2]-pca[2]}, tf[3] = {pb[0]-pa[0], pb[1]-pa[1], pb[2]-pa[2]};
    double base = sqrt(tg[0]*tg[0]+tg[1]*tg[1]+tg[2]*tg[2]);
    /* all tracks observed at both a and b */
    static Obs al[MAX_TRACKS]; int nal = 0;
    for (int i = 0; i < MAX_TRACKS; i++) if (tracks[i].alive && tracks[i].obs.n >= 2) { int ka = 0, kb = 0; for (int k = 0; k < tracks[i].obs.n; k++) { if (tracks[i].obs.cid[k] == a->id) ka = 1; if (tracks[i].obs.cid[k] == b->id) kb = 1; } if (ka && kb) al[nal++] = tracks[i].obs; }
    double rall[3], rall_g[3], rdr[3] = {-1, 90, 0}, rdr_g[3] = {-1, 90, 0}; double te[3];
    f3_pair(al, nal, 0, 0, a->id, b->id, rall, Ra, pa, Rb, pb, tf, te, 0);
    f3_pair(al, nal, 0, 0, a->id, b->id, rall_g, Rgca, pca, Rgcb, pcb, tg, 0, 0);
    /* dropped (n==2) tracks: pair of most common (cid0,cid1) */
    int ndr = 0; int pa_id = -1, pb_id = -1;
    if (f3_ndr > 0) {
        int best = 0; for (int i = 0; i < f3_ndr; i++) { int c = 0; for (int j = 0; j < f3_ndr; j++) if (f3_dr[j].cid[0] == f3_dr[i].cid[0] && f3_dr[j].cid[1] == f3_dr[i].cid[1]) c++; if (c > best) { best = c; pa_id = f3_dr[i].cid[0]; pb_id = f3_dr[i].cid[1]; } }
        int ja = clone_index(pa_id), jb = clone_index(pb_id);
        if (ja >= 0 && jb >= 0) {
            const Clone *A = &clones[ja], *B = &clones[jb]; double R1[9], p1[3], R2[9], p2[3], g1[9], q1[3], g2[9], q2[3], gc1[9], gc2[9], c1[3], c2[3], t2[3];
            camera_pose(A, R1, p1); camera_pose(B, R2, p2); or_gt(or_cfr[A->id & 1023], g1, q1, 0); or_gt(or_cfr[B->id & 1023], g2, q2, 0);
            m3mul(g1, R_bc, gc1); m3vec(g1, p_bc, t2); for (int i = 0; i < 3; i++) c1[i] = q1[i] + t2[i];
            m3mul(g2, R_bc, gc2); m3vec(g2, p_bc, t2); for (int i = 0; i < 3; i++) c2[i] = q2[i] + t2[i];
            double tg2[3] = {c2[0]-c1[0], c2[1]-c1[1], c2[2]-c1[2]}, tf2[3] = {p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2]};
            f3_pair(f3_dr, f3_ndr, 0, 0, pa_id, pb_id, rdr, R1, p1, R2, p2, tg2, 0, 0);
            f3_pair(f3_dr, f3_ndr, 0, 0, pa_id, pb_id, rdr_g, gc1, c1, gc2, c2, tg2, 0, 0);
            ndr = f3_ndr; (void)tf2;
        }
    }
    f3_ndr = 0;
    /* filter relative direction sigma */
    double C[9]; int oa = CORE + 6 * ia + 3, ob = CORE + 6 * ib + 3;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) C[3*i+j] = Pm[(oa+i)*MAXD+oa+j] + Pm[(ob+i)*MAXD+ob+j] - Pm[(oa+i)*MAXD+ob+j] - Pm[(ob+i)*MAXD+oa+j];
    double th[3] = {tg[0], tg[1], tg[2]}; f3_unit(th); double Ct[3]; m3vec(C, th, Ct); double ttr = C[0]+C[4]+C[8] - (th[0]*Ct[0]+th[1]*Ct[1]+th[2]*Ct[2]);
    double sigf = base > 0.02 ? sqrt(fmax(ttr, 0) / 2) / base * 57.29578 : 90; /* rms perpendicular per axis */
    double vg[3], vfg[3]; or_gt(or_k, 0, 0, vg); memcpy(vfg, vel, sizeof vfg);
    double vgn = sqrt(vg[0]*vg[0]+vg[1]*vg[1]+vg[2]*vg[2]);
    fprintf(stderr, "F3D %d %.3f %d %d | fil %.2f sigf %.2f | all %.2f %.2f %d | allgt %.2f %.2f | drp %.2f %.2f %d %d | drpgt %.2f %.2f | vel %.2f %.3f %.3f\n",
        or_k, base, nal, 0, base > 0.02 ? f3_ang(tf, tg) : -1.0, sigf, rall[0], rall[1], (int)rall[2], rall_g[0], rall_g[1], rdr[0], rdr[1], (int)rdr[2], ndr, rdr_g[0], rdr_g[1],
        vgn > 0.3 ? f3_ang(vfg, vg) : -1.0, vgn, sqrt(vfg[0]*vfg[0]+vfg[1]*vfg[1]+vfg[2]*vfg[2]));
}
#endif
