"""mk_po.py: tav_mhy.c -> tav_po.c : adds SP ring (sparse long-horizon clone ring behind dense window), OC_YAW nullspace projection, MHY guardrails."""
import re
import sys
s=open(sys.argv[1]).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(a,s.count(a)); s=s.replace(a,b)
# 1. sizes
rep('static int nclones, clone_counter, frames_since_clone;','''#ifndef OC_YAW
#define OC_YAW 0
#endif
#ifndef SP
#define SP 0
#endif
#ifndef SP_RING
#define SP_RING 4
#endif
#ifndef SP_GAP
#define SP_GAP 40
#endif
#ifndef SP_HMAX
#define SP_HMAX 200
#endif
#define MAX_DENSE 8
static int nclones, clone_counter, frames_since_clone;
static int sp_nring, sp_last_prom;''')
# 2. window conditions
n1=s.count('nclones > MAX_CLONES'); n2=s.count('nclones == MAX_CLONES'); print('conds',n1,n2)
s=s.replace('nclones > MAX_CLONES','(nclones - sp_nring) > MAX_DENSE').replace('nclones == MAX_CLONES','(nclones - sp_nring) == MAX_DENSE')
# 3. clones[0] -> clones[sp_nring] in 'oldest' sites
c0=len(re.findall(r'int oldest = clones\[0\]\.id',s)); print('oldest sites',c0)
s=s.replace('int oldest = clones[0].id','int oldest = clones[sp_nring].id')
# 4. takes exempt when promoting
pat='tracks[i].alive && o->n >= min_obs && o->cid[0] == oldest'; print('take sites',s.count(pat))
s=s.replace(pat,pat+' && !SP_KEEP')
pat2='if (o->cid[j] != oldest)'; print('strip sites',s.count(pat2))
s=s.replace(pat2,'if (o->cid[j] != oldest || sp_last_prom)')
# 5. remove_oldest_clone generalised
a=s.index('static void remove_oldest_clone(void) {'); b=s.index('static int clone_index(int id)')
new='''#if SP
static int sp_promote_ok(void) {   /* the dense oldest clone is about to leave: keep it as a ring clone? */
    if ((nclones - sp_nring) < MAX_DENSE) return 0;
    int prev = sp_nring ? clones[sp_nring - 1].id : -100000;
    return (clones[sp_nring].id - prev) * clone_every >= SP_GAP;
}
#define SP_KEEP sp_promote_ok()
static void sp_strip(int id);
#else
#define SP_KEEP 0
#endif
static void remove_clone_at(int idx) {
    int newD = D - 6, s0 = CORE + 6 * idx;
    for (int i = 0; i < newD; i++) {
        int si = i < s0 ? i : i + 6;
        for (int j = 0; j < newD; j++) {
            int sj = j < s0 ? j : j + 6;
            Pm[i * MAXD + j] = Pm[si * MAXD + sj];
        }
    }
    D = newD;
    memmove(clones + idx, clones + idx + 1, (nclones - 1 - idx) * sizeof(Clone));
    nclones--;
}
static void remove_oldest_clone(void) {
#if SP
    sp_last_prom = 0;
    { int newest = clones[nclones - 1].id;   /* expire over-age ring clones */
      while (sp_nring > 0 && (newest - clones[0].id) * clone_every > SP_HMAX) { int id = clones[0].id; remove_clone_at(0); sp_nring--; sp_strip(id); } }
    if (sp_promote_ok()) {
        sp_nring++; sp_last_prom = 1;
        if (sp_nring > SP_RING) { int id = clones[0].id; remove_clone_at(0); sp_nring--; sp_strip(id); }
        return;
    }
    if (sp_nring > 0) { remove_clone_at(sp_nring); return; }
#endif
    int newD = D - 6;
    if (F_CLONEV) {
        for (int i = 0; i < newD; i++) {
            int si = i < CORE ? i : i + 6;
            if (si != i) memmove(Pm + i * MAXD, Pm + si * MAXD, CORE * sizeof(double));
            memmove(Pm + i * MAXD + CORE, Pm + si * MAXD + CORE + 6, (newD - CORE) * sizeof(double));
        }
    } else
    for (int i = 0; i < newD; i++) {
        int si = i < CORE ? i : i + 6;
        for (int j = 0; j < newD; j++) {
            int sj = j < CORE ? j : j + 6;
            Pm[i * MAXD + j] = Pm[si * MAXD + sj];
        }
    }
    D = newD;
    memmove(clones, clones + 1, (nclones - 1) * sizeof(Clone));
    nclones--;
}

'''
s=s[:a]+new+s[b:]
# reset of ring on re-init: nclones=0 sites
print('reset sites',s.count('nclones = 0;'))
s=s.replace('nclones = 0;','nclones = 0; sp_nring = 0; sp_last_prom = 0;')
# 6. sp_strip definition before msckf_update
rep('static int feature_rows(const Obs *o_in, int *nrows) {','''#if SP
static void sp_strip(int id) {
    int sv = sp_last_prom; sp_last_prom = 0;
    for (int i = 0; i < MAX_TRACKS; i++) {
        Obs *o = &tracks[i].obs; int k = 0;
        for (int j = 0; j < o->n; j++) if (o->cid[j] != id) { o->cid[k] = o->cid[j]; o->x[k] = o->x[j]; o->y[k] = o->y[j]; k++; }
        o->n = k;
    }
#if EDGE
    edge_drop_clone(id);
#endif
    sp_last_prom = sv;
}
#endif
static int feature_rows(const Obs *o_in, int *nrows) {''')
# 7. OC yaw nullspace projection in feature_rows (before left null space of Hf)
rep('    for (int c = 0; c < 3; c++) { /* left null space of Hf */','''#if OC_YAW
    { /* observability-constrained Jacobian: project out the yaw (gravity-axis rotation) null direction from [Hx | Hf] (right perturbation: dtheta_c = R_c^T z, dp_c = z x p_c, dpf = z x pf) */
      double N[6 * MAX_OBS], Nf[3] = {-pf[1], pf[0], 0}, nn = Nf[0] * Nf[0] + Nf[1] * Nf[1];
      for (int jj = 0; jj < nnz; jj += 6) {
          const Clone *cl = &clones[(nzc[jj] - CORE) / 6];
          N[jj] = cl->R[6]; N[jj + 1] = cl->R[7]; N[jj + 2] = cl->R[8]; N[jj + 3] = -cl->p[1]; N[jj + 4] = cl->p[0]; N[jj + 5] = 0;
          for (int q = 0; q < 6; q++) nn += N[jj + q] * N[jj + q];
      }
      for (int i = 0; i < m; i++) {
          double a = Hf[i * 3] * Nf[0] + Hf[i * 3 + 1] * Nf[1] + Hf[i * 3 + 2] * Nf[2];
          for (int jj = 0; jj < nnz; jj++) a += Hx[i * MAXD + nzc[jj]] * N[jj];
          a /= nn;
          for (int jj = 0; jj < nnz; jj++) Hx[i * MAXD + nzc[jj]] -= a * N[jj];
          for (int c = 0; c < 3; c++) Hf[i * 3 + c] -= a * Nf[c];
      }
    }
#endif
    for (int c = 0; c < 3; c++) { /* left null space of Hf */''')
open(sys.argv[2],'w').write(s)
