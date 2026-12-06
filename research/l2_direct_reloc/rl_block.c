/* ===== L2 relocalization replay (offline side-table; switch RL default OFF) ===== */
#ifndef RL
#define RL 0
#endif
#ifndef RL_ST
#define RL_ST 0.05
#endif
#ifndef RL_SR
#define RL_SR 0.026
#endif
#ifndef RL_GATE
#define RL_GATE 16.8
#endif
#ifndef RL_SCALE
#define RL_SCALE 1.0
#endif
#if OR && RL
typedef struct { short fi, q, j; float Rr[9], tr[3], st, sr; } rl_rec;
static const rl_rec rl_tab[] = {
#include "RL_TAB_PLACEHOLDER"
};
#define RL_N ((int)(sizeof rl_tab / sizeof rl_tab[0]))
#define RLK 128
static double rl_p[RLK][3], rl_R[RLK][9], rl_Pp[RLK][3], rl_th[RLK]; static int rl_have[RLK]; static long rl_nupd, rl_ngate, rl_nrec;
static void rl_step(int k) {
    if (k % 12) return; int s = k / 12; if (s >= RLK) return;
    for (int n = 0; n < RL_N; n++) {
        const rl_rec *m = &rl_tab[n]; if (m->fi != or_i || m->q != k) continue; int js = m->j / 12; if (js >= RLK || !rl_have[js]) continue;
        rl_nrec++;
        double Rrt[9], Rcj[9], Rcq[9], Rq[9], t[3], pcj[3], pcq[3], tmp[3], pz[3], Rbt[9];
        for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) Rrt[3*a+c] = m->Rr[3*c+a];
        m3mul(rl_R[js], R_bc, Rcj); m3mul(Rcj, Rrt, Rcq);
        m3vec(rl_R[js], p_bc, tmp); for (int i = 0; i < 3; i++) pcj[i] = rl_p[js][i] + tmp[i];
        for (int i = 0; i < 3; i++) t[i] = m->tr[i]; m3vec(Rcq, t, tmp); for (int i = 0; i < 3; i++) pcq[i] = pcj[i] - tmp[i];
        for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) Rbt[3*a+c] = R_bc[3*c+a];
        m3mul(Rcq, Rbt, Rq); m3vec(Rq, p_bc, tmp); for (int i = 0; i < 3; i++) pz[i] = pcq[i] - tmp[i];
        double dn = sqrt(t[0]*t[0] + t[1]*t[1] + t[2]*t[2]), sth2 = rl_th[js], st = m->st * RL_SCALE, sr = m->sr * RL_SCALE;
        double Re[9], Rtm[9]; for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) Rtm[3*a+c] = R[3*c+a];
        m3mul(Rtm, Rq, Re);
        double th[3] = {(Re[7] - Re[5]) / 2, (Re[2] - Re[6]) / 2, (Re[3] - Re[1]) / 2}; double ss = sqrt(th[0]*th[0]+th[1]*th[1]+th[2]*th[2]);
        double ang = acos(fmax(-1.0, fmin(1.0, (Re[0] + Re[4] + Re[8] - 1) / 2)));
        if (ss > 1e-9) for (int i = 0; i < 3; i++) th[i] *= ang / ss;
        double r[6], sg[6]; memset(or_H, 0, sizeof(double) * 6 * MAXD);
        for (int i = 0; i < 3; i++) { sg[i] = sqrt(st*st + rl_Pp[js][i] + dn*dn*sth2); r[i] = (pz[i] - pos[i]) / sg[i]; or_H[i*MAXD + P + i] = 1.0 / sg[i]; }
        double sgr = sqrt(sr*sr + sth2);
        for (int i = 0; i < 3; i++) { sg[3+i] = sgr; r[3+i] = th[i] / sgr; or_H[(3+i)*MAXD + TH + i] = 1.0 / sgr; }
        /* strict Mahalanobis gate: chi2 = r^T (H P H^T + I)^-1 r over 6 rows (r is whitened innovation) */
        int ix[6] = {P, P+1, P+2, TH, TH+1, TH+2}; double S[36], y[6];
        for (int a = 0; a < 6; a++) for (int c = 0; c < 6; c++) S[6*a+c] = Pm[ix[a]*MAXD + ix[c]] / (sg[a]*sg[c]) + (a == c);
        for (int a = 0; a < 6; a++) y[a] = r[a];
        double chi = 0; { double L[36] = {0}; int ok = 1;
          for (int a = 0; a < 6 && ok; a++) for (int c = 0; c <= a; c++) { double v = S[6*a+c]; for (int q = 0; q < c; q++) v -= L[6*a+q]*L[6*c+q];
              if (a == c) { if (v <= 0) { ok = 0; break; } L[6*a+a] = sqrt(v); } else L[6*a+c] = v / L[6*c+c]; }
          if (!ok) continue; double z[6]; for (int a = 0; a < 6; a++) { double v = y[a]; for (int q = 0; q < a; q++) v -= L[6*a+q]*z[q]; z[a] = v / L[6*a+a]; chi += z[a]*z[a]; } }
        if (chi > RL_GATE) { rl_ngate++; continue; }
        upd_reuse = 0; update(r, or_H, 6, 1.0, INFINITY); rl_nupd++;
    }
    rl_have[s] = 1; memcpy(rl_p[s], pos, 24); memcpy(rl_R[s], R, 72);
    for (int i = 0; i < 3; i++) rl_Pp[s][i] = Pm[(P + i) * MAXD + P + i];
    rl_th[s] = (Pm[TH * MAXD + TH] + Pm[(TH + 1) * MAXD + TH + 1] + Pm[(TH + 2) * MAXD + TH + 2]) / 3;
    if (k % 600 == 588) fprintf(stderr, "RLS %ld %ld %ld\n", rl_nrec, rl_nupd, rl_ngate);
}
#endif
