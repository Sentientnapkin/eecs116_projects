"""tav.c + SF_LOG patch (mk_log) + SUPER switch -> tav_f4.c.  SUPER=0 default => bit-identical to base. SUPER_A = exponent on fitted noise scale."""
import subprocess; subprocess.run(['python3','mk_log.py'],check=True)
s=open('tav_log.c').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep('#ifndef SF_LOG\n#define SF_LOG 0\n#endif\n#if SF_LOG\nstatic int sf_cfr[4096];',
 '''#ifndef SF_LOG
#define SF_LOG 0
#endif
#ifndef SUPER
#define SUPER 0   /* f4: sensitivity-based per-track noise scale from (parallax, last-depth, triangulation conditioning); fitted on val90 GT-pose residuals */
#endif
#ifndef SUPER_A
#define SUPER_A 1.0
#endif
#ifndef SUPER_LO
#define SUPER_LO 0.6
#endif
#ifndef SUPER_HI
#define SUPER_HI 1.7
#endif
#ifndef SUPER_BP
#define SUPER_BP -0.147
#endif
#ifndef SUPER_BD
#define SUPER_BD 0.038
#endif
#ifndef SUPER_BL
#define SUPER_BL 0.209
#endif
static double sf_leig, sf_lratio;
#if SF_LOG
static int sf_cfr[4096];''')
rep('static double sf_leig, sf_lratio;\nstatic void sf_log','static void sf_log')
rep('#if SF_LOG\n    sf_leig = lmin; sf_lratio = lmin / (lmax > 0 ? lmax : 1);\n#endif','    sf_leig = lmin; sf_lratio = lmin / (lmax > 0 ? lmax : 1);')
rep('''      if (last_t - t_start >= FC_RMAX_T0 && rr_ > FC_RMAX) fc_hw = FC_RMAX / rr_; }
#else''','''      if (last_t - t_start >= FC_RMAX_T0 && rr_ > FC_RMAX) fc_hw = FC_RMAX / rr_; }
#if SUPER
    { /* ray angle between first and last observation, depth in the last camera */
      double dr[2][3], dN = 0;
      for (int e = 0; e < 2; e++) { int k = e ? o.n - 1 : 0; double Rwc[9], pwc[3], u[3] = {o.x[k], o.y[k], 1.0}, d[3], dp[3], pc[3];
        camera_pose(&clones[ci[k]], Rwc, pwc); m3vec(Rwc, u, d); double nn = sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]); for (int i = 0; i < 3; i++) dr[e][i] = d[i] / nn;
        for (int i = 0; i < 3; i++) dp[i] = pf[i] - pwc[i]; m3tvec(Rwc, dp, pc); dN = pc[2]; }
      double cs = dr[0][0]*dr[1][0] + dr[0][1]*dr[1][1] + dr[0][2]*dr[1][2]; if (cs > 1) cs = 1;
      double zp = (log(acos(cs) * 57.29578 + 0.1) - 1.9134) / 0.9693, zd = (log(dN + 0.1) - 1.7286) / 0.8571, zl = (log(sf_lratio + 1e-9) + 6.2978) / 1.8814;
      double sc = exp(SUPER_BP * zp + SUPER_BD * zd + SUPER_BL * zl), wsc = pow(sc, -SUPER_A);
      if (wsc < SUPER_LO) wsc = SUPER_LO; if (wsc > SUPER_HI) wsc = SUPER_HI;
      fc_hw *= wsc; }
#endif
#else''')
open('tav_f4.c','w').write(s)
