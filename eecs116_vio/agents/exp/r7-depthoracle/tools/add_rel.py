"""add_rel.py : one-off edit that added the relative-depth (ODEP_REL) mode to tools/patch_dep.py (kept for the record;
already applied, do not re-run). The original absolute-only patch is tools/patch_dep_abs_backup.py."""
p = 'tools/patch_dep.py'
s = open(p, newline='').read()


def R(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


# (a) switches
R('''#ifndef ODEP_CAL_N
#define ODEP_CAL_N 50
#endif''', '''#ifndef ODEP_CAL_N
#define ODEP_CAL_N 50
#endif
#ifndef ODEP_REL
#define ODEP_REL 0     /* 1: relative (scale-free) log-depth rows; the per-anchor-frame bias b is eliminated per frame */
#endif
#ifndef ODEP_SCN
#define ODEP_SCN 0     /* 1: actual per-pixel log sd by scene (ro 0.18, wa 0.075, fo 0.60) instead of ODEP_IID */
#endif
#ifndef ODEP_OUTP
#define ODEP_OUTP 0.0  /* outlier fraction */
#endif
#ifndef ODEP_OUTK
#define ODEP_OUTK 5.0  /* outlier sd multiplier */
#endif
#ifndef ODEP_EVERY
#define ODEP_EVERY 1   /* depth rows only for anchor frames with frame_index % ODEP_EVERY == 0 */
#endif
#ifndef ODEP_WAONLY
#define ODEP_WAONLY 0  /* depth rows only on warehouse flights */
#endif
#ifndef ODEP_VB
#define ODEP_VB 0.25   /* gate: prior variance of the eliminated frame bias b (log^2) */
#endif
#ifndef ODEP_DGATE
#define ODEP_DGATE 0.3 /* rel: drop a depth if |log(meas/filter) - frame median| > this */
#endif
#ifndef ODEP_NMIN
#define ODEP_NMIN 3    /* rel: depth features needed per anchor frame */
#endif''')
R('static double od_bep, od_cal; static long od_ncal;', 'static double od_bep, od_cal; static long od_ncal, od_elimd;')
R('od_steps, od_tmiss, od_seen, od_valid, od_rows);', 'od_steps, od_tmiss, od_seen, od_valid, od_rows, od_elimd);')
R('valid %ld rows\\n"', 'valid %ld rows %ld elim\\n"')
# (c) od_feat: frame / scene gating and the relative noise model (log space)
R('''        od_pose(f, Rw[k], pw[k]); if (!k) f0 = f;
    }
    od_seen++;''', '''        od_pose(f, Rw[k], pw[k]); if (!k) f0 = f;
    }
    if (ODEP_EVERY > 1 && f0 % ODEP_EVERY) return 0;
    if (ODEP_WAONLY && od_scene[od_i] != 1) return 0;
    od_seen++;''')
R('''    double e = ODEP_IID * od_gauss(hk + 5);''', '''#if ODEP_REL
    { double sg = ODEP_SCN ? (od_scene[od_i] == 0 ? 0.18 : od_scene[od_i] == 1 ? 0.075 : 0.60) : ODEP_IID, g1 = od_gauss(hk + 5);
      if (ODEP_OUTP > 0 && ((od_mix(hk + 3) >> 11) + 0.5) / 9007199254740992.0 < ODEP_OUTP) g1 *= ODEP_OUTK;
      double bf = ODEP_SH * od_bep + ODEP_PF * od_gauss(od_mix((unsigned long long)f0 * 7919ull + (unsigned long long)od_i * 1000003ull + 99) ^ ((unsigned long long)ODEP_SEED << 40));
      *dz = dt * exp(bf + sg * g1); *sd = ODEP_SD; od_valid++; return 1; }
#endif
    double e = ODEP_IID * od_gauss(hk + 5);''')
# (d) pre-pass + elimination, after od_feat
R('''    *dz = dt * exp(b) * (1 + e); *sd = ODEP_SD * dt; od_valid++;
    return 1;
}
#endif
''', '''    *dz = dt * exp(b) * (1 + e); *sd = ODEP_SD * dt; od_valid++;
    return 1;
}
#if ODEP_REL
static double od_hb[MAX_ROWS], od_bq[MAX_BATCH], od_blz[MAX_BATCH]; static int od_hg[MAX_ROWS], od_bok[MAX_BATCH], od_bgid[MAX_BATCH];
/* per batch: oracle log-depth of each point feature + its residual vs the filter's own triangulation; within each anchor
   frame drop |q - median q| > ODEP_DGATE, and keep a frame only with >= ODEP_NMIN depths (filter quantities only) */
static void od_prepass(Obs *batch, int nbatch) {
    memset(od_hg, 0xff, sizeof od_hg); memset(od_hb, 0, sizeof od_hb);
    for (int b = 0; b < nbatch; b++) {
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
    }
    static double tq[MAX_BATCH]; static int mem[MAX_BATCH], done[MAX_BATCH];
    for (int b = 0; b < nbatch; b++) done[b] = 0;
    for (int b = 0; b < nbatch; b++) {
        if (!od_bok[b] || done[b]) continue;
        int n = 0;
        for (int b2 = b; b2 < nbatch; b2++) if (od_bok[b2] && !done[b2] && od_bgid[b2] == od_bgid[b]) { mem[n] = b2; tq[n] = od_bq[b2]; n++; done[b2] = 1; }
        for (int a = 1; a < n; a++) { double v = tq[a]; int j = a - 1; while (j >= 0 && tq[j] > v) { tq[j + 1] = tq[j]; j--; } tq[j + 1] = v; }
        double med = n & 1 ? tq[n / 2] : 0.5 * (tq[n / 2 - 1] + tq[n / 2]);
        int good = 0;
        for (int k = 0; k < n; k++) { if (fabs(od_bq[mem[k]] - med) > ODEP_DGATE) od_bok[mem[k]] = 0; else good++; }
        if (good < ODEP_NMIN) for (int k = 0; k < n; k++) od_bok[mem[k]] = 0;
    }
}
/* eliminate each anchor frame's bias b: Householder on the stacked rows' b-column (od_hb) of that frame, drop the pivot row */
static int od_elim(int nrows) {
    static int idx[MAX_ROWS]; static double v[MAX_ROWS];
    for (;;) {
        int g = -1;
        for (int i = 0; i < nrows; i++) if (od_hg[i] >= 0) { g = od_hg[i]; break; }
        if (g < 0) break;
        int n = 0; double nn = 0;
        for (int i = 0; i < nrows; i++) if (od_hg[i] == g) { idx[n++] = i; nn += od_hb[i] * od_hb[i]; od_hg[i] = -2; }
        if (nn < 1e-30) continue;
        double norm = sqrt(nn), alpha = od_hb[idx[0]] > 0 ? -norm : norm, vn = 0;
        for (int k = 0; k < n; k++) v[k] = od_hb[idx[k]];
        v[0] -= alpha;
        for (int k = 0; k < n; k++) vn += v[k] * v[k];
        if (vn < 1e-30) continue;
        for (int j = 0; j < D; j++) {
            double s_ = 0; for (int k = 0; k < n; k++) s_ += v[k] * Hbig[idx[k] * MAXD + j];
            s_ *= 2 / vn; for (int k = 0; k < n; k++) Hbig[idx[k] * MAXD + j] -= s_ * v[k];
        }
        { double s_ = 0; for (int k = 0; k < n; k++) s_ += v[k] * rbig[idx[k]];
          s_ *= 2 / vn; for (int k = 0; k < n; k++) rbig[idx[k]] -= s_ * v[k]; }
        int p = idx[0]; /* the pivot row now carries all of b: remove it */
        memmove(Hbig + p * MAXD, Hbig + (p + 1) * MAXD, (size_t)(nrows - p - 1) * MAXD * sizeof(double));
        memmove(rbig + p, rbig + p + 1, (size_t)(nrows - p - 1) * sizeof(double));
        memmove(od_hb + p, od_hb + p + 1, (size_t)(nrows - p - 1) * sizeof(double));
        memmove(od_hg + p, od_hg + p + 1, (size_t)(nrows - p - 1) * sizeof(int));
        nrows--; od_elimd++;
    }
    return nrows;
}
#endif
#endif
''')
# (e) depth row: relative branch (log depth, b-column hbv)
R('''DEPROW = r\'\'\'#if ODEP
    if (od_row == 1) {''', '''DEPROW = r\'\'\'#if ODEP && ODEP_REL
    int od_hasd = od_bok[g_cur_b]; double hbv[2 * MAX_OBS + OD_XR];
    for (int i = 0; i < m; i++) hbv[i] = 0;
    if (od_hasd) {
        const Clone *c = &clones[ci[0]]; double Rwc[9], pwc[3], dpt[3], pc[3], u[3], sku[9], tmp[3], w = (PIXEL_STD / fx) / ODEP_SD;
        camera_pose(c, Rwc, pwc); for (int i = 0; i < 3; i++) dpt[i] = pf[i] - pwc[i]; m3tvec(Rwc, dpt, pc);
        if (pc[2] < 0.05) od_hasd = 0;
        else {
            double iz = 1 / pc[2];
            for (int i = 0; i < 3; i++) tmp[i] = pf[i] - c->p[i]; m3tvec(c->R, tmp, u); skew(u, sku);
            memset(Hx + m * MAXD, 0, MAXD * sizeof(double));
            int off = CORE + 6 * ci[0];
            rr[m] = w * (od_blz[g_cur_b] - log(pc[2])); hbv[m] = w;
            for (int cc = 0; cc < 3; cc++) {
                double s_th = 0, s_p = 0;
                for (int t = 0; t < 3; t++) { s_th += R_bc[3 * t + 2] * sku[3 * t + cc]; s_p += R_bc[3 * t + 2] * c->R[3 * cc + t]; }
                Hx[m * MAXD + off + cc] = w * iz * s_th; Hx[m * MAXD + off + 3 + cc] = -w * iz * s_p; Hf[m * 3 + cc] = w * iz * s_p;
            }
            m++; od_rows++;
        }
    }
#elif ODEP
    if (od_row == 1) {''')
# absolute-mode hook call is not used in REL mode (the pre-pass already drew the depth)
R('''    '#if ODEP\\n    double od_dz = 0, od_sd = 1; int od_row = od_feat(&o, ci, &od_dz, &od_sd);\\n#endif\\n''',
  '''    '#if ODEP && !ODEP_REL\\n    double od_dz = 0, od_sd = 1; int od_row = od_feat(&o, ci, &od_dz, &od_sd);\\n#endif\\n''')
# (f)-(i): new rep() calls appended before the final write
R('''open(out, 'w').write(s)''', '''# relative mode: carry the b-column through the null-space projection, add its prior to the gate, store it per stacked row,
# and eliminate b per anchor frame in build_rows
rep('        for (int i = c; i < m; i++) rr[i] -= s * v[i];\\n    }\\n    int k0 = m - 3;\\n',
    '        for (int i = c; i < m; i++) rr[i] -= s * v[i];\\n#if ODEP && ODEP_REL\\n'
    '        if (od_hasd) { double sb = 0; for (int i = c; i < m; i++) sb += v[i] * hbv[i]; sb *= 2 / vn; for (int i = c; i < m; i++) hbv[i] -= sb * v[i]; }\\n'
    '#endif\\n    }\\n    int k0 = m - 3;\\n', within=FR)
rep('    if (!cholesky(Sm, k0)) return 0;\\n',
    '#if ODEP && ODEP_REL\\n    if (od_hasd) for (int a = 0; a < k0; a++) for (int b2 = 0; b2 < k0; b2++) Sm[a * k0 + b2] += ODEP_VB * hbv[3 + a] * hbv[3 + b2];\\n#endif\\n'
    '    if (!cholesky(Sm, k0)) return 0;\\n', within=FR)
rep('        rbig[*nrows + a] = hw * r0[a];\\n    }\\n    *nrows += k0;\\n',
    '        rbig[*nrows + a] = hw * r0[a];\\n    }\\n#if ODEP && ODEP_REL\\n'
    '    for (int a = 0; a < k0; a++) { od_hb[*nrows + a] = od_hasd ? hw * hbv[3 + a] : 0; od_hg[*nrows + a] = od_hasd ? od_bgid[g_cur_b] : -1; }\\n'
    '#endif\\n    *nrows += k0;\\n', within=FR)
BR = 'static int build_rows(Obs *batch, int nbatch) {'
rep('    int nrows = 0;\\n    for (int b = 0; b < nbatch; b++) { g_cur_b = b; if (!g_dx) gflag[b] = 0; feature_rows(&batch[b], &nrows); }\\n',
    '    int nrows = 0;\\n#if ODEP && ODEP_REL\\n    od_prepass(batch, nbatch);\\n#endif\\n'
    '    for (int b = 0; b < nbatch; b++) { g_cur_b = b; if (!g_dx) gflag[b] = 0; feature_rows(&batch[b], &nrows); }\\n'
    '#if ODEP && ODEP_REL\\n    nrows = od_elim(nrows);\\n#endif\\n', within=BR)
open(out, 'w').write(s)''')
open(p, 'w', newline='').write(s)
print('ok')
