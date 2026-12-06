/* ===== Track A v0: thinned (non-uniform) clone window, same state size (default OFF) =====
 * Instead of dropping the oldest clone, keep SP_DENSE newest clones dense and thin the older ones geometrically (drop the interior clone
 * with the smallest neighbour span; the oldest goes only beyond SP_HMAX frames). The clone to be marginalised next is rotated to index 0
 * (clone-block permutation of P), so all the existing "clones[0] goes next" machinery (take/pre-take, marginalisation, obs removal) is reused;
 * tracks born before it keep their other observations, i.e. the MSCKF update now sees baselines up to ~SP_HMAX frames. */
#ifndef SP
#define SP 0
#endif
#ifndef SP_DENSE
#define SP_DENSE 4
#endif
#ifndef SP_HMAX
#define SP_HMAX 200
#endif
#if SP
static double sp_tmp[MAXD * MAXD];
static void sp_select(void) {
    if (nclones != MAX_CLONES) return;
    int newest = clones[nclones - 1].id, cand = 0;
    if ((newest - clones[0].id) * CLONE_EVERY <= SP_HMAX) {
        int best = 1 << 30; cand = -1;
        for (int i = 1; i + 1 < nclones - SP_DENSE + 1 && i < nclones - SP_DENSE; i++) {
            int gap = clones[i + 1].id - clones[i - 1].id;
            if (gap < best) { best = gap; cand = i; }
        }
        if (cand < 0) cand = 0;
    }
    if (cand == 0) return;
    /* new clone order: cand, 0, 1, ..., (cand-1), (cand+1), ... */
    int perm[MAX_CLONES + 1], k = 0; perm[k++] = cand;
    for (int i = 0; i < nclones; i++) if (i != cand) perm[k++] = i;
    int src[MAXD];  /* new index -> old index */
    for (int i = 0; i < CORE; i++) src[i] = i;
    for (int c = 0; c < nclones; c++) for (int j = 0; j < 6; j++) src[CORE + 6 * c + j] = CORE + 6 * perm[c] + j;
    for (int i = 0; i < D; i++) for (int j = 0; j < D; j++) sp_tmp[i * MAXD + j] = Pm[src[i] * MAXD + src[j]];
    for (int i = 0; i < D; i++) memcpy(Pm + i * MAXD, sp_tmp + i * MAXD, D * sizeof(double));
    static Clone ct[MAX_CLONES + 1];
    for (int c = 0; c < nclones; c++) ct[c] = clones[perm[c]];
    memcpy(clones, ct, nclones * sizeof(Clone));
}
#endif
/* ===== end Track A v0 ===== */
