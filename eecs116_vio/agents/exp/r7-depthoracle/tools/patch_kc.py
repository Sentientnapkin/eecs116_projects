"""patch_kc.py IN.c OUT.c : r5-deadskip, bit-exact KLT template reuse in the integer-SIMD KLT (klt_i) of r4.c.

The template part of klt_i (10x10 bilinear samples of the PREVIOUS image around (x0, y0), its gradients, the 2x2 Hessian,
det and min eigenvalue, per pyramid level) is a pure function of (image, x0, y0). Two calls compute it again:
 R5_KC : the forward-backward check of frame t runs klt(cur=I_t, x0 = the track's new position nx, ny). If the track
         survives, t->x = nx, so frame t+1's forward klt(prev=I_t, x0 = nx) builds the same template. The backward call
         stores it per track slot; the forward call reuses it when (image buffer, its pyramid generation, x0 bits, y0 bits)
         match. Half the tracks get an FB check each frame (FB_PERIOD 2), so half the forward templates are free.
 R5_PRE: at the end of frame t, when frame t+1 is predicted to be a clone frame (the peak frames), the forward templates
         that are not cached yet are built for every live track (moves that work to frame t).
The cache is keyed, so a wrong prediction or a moved track only costs fuel, never changes a result. The arithmetic is the
same code (klt_tmpl), and no fast-math is used, so the stored doubles are the ones the original code computes."""
import sys
s = open(sys.argv[1]).read()

def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:80])
    s = s.replace(old, new)

# 1. klt_i: factor the template block into klt_tmpl, add the cache
old_head = """static int gov_klt_cnt;
static int klt_i(int prev, int cur, double x0, double y0, double gx, double gy, double *ox, double *oy) {
    gov_klt_cnt++;
    v128_t T[8], GX[8], GY[8];
    double dx = gx - x0, dy = gy - y0, err = 1e9;"""
R5DEF = """#ifndef R5_KC
#define R5_KC 1   /* r5-deadskip: reuse the backward-KLT template of frame t in frame t+1's forward KLT (bit-identical) */
#endif
#ifndef R5_PRE
#define R5_PRE 1  /* r5-deadskip: before a predicted clone frame, build the missing forward templates at the end of the frame before */
#endif
#define R5_ANY (R5_KC || R5_PRE)
"""
new_head = """static int gov_klt_cnt;
/* template of one level: 10x10 samples at (px - 4.5 + u, py - 4.5 + v); A: u 0..7, C: u 1..8, B: u 2..9.
   h = {hxx, hxy, hyy, det, mineig} */
static inline void klt_tmpl(const uint8_t *I0, int w, double px, double py, v128_t *T, v128_t *GX, v128_t *GY, double *h) {
    double X = px - 4.5, Y = py - 4.5;
    int xi = (int)X, yi = (int)Y, f8 = (int)((X - xi) * 256 + 0.5), f15 = (int)((Y - yi) * 32767 + 0.5);
    const v128_t w0 = wasm_i16x8_splat((short)(256 - f8)), w1 = wasm_i16x8_splat((short)f8), W0 = wasm_i16x8_splat((short)(32767 - f15)), W1 = wasm_i16x8_splat((short)f15);
    v128_t hA[11], hB[11], hC[11];
    const uint8_t *p = I0 + yi * w + xi;
    for (int r = 0; r < 11; r++, p += w) { hA[r] = kh(p, w0, w1); hC[r] = kh(p + 1, w0, w1); hB[r] = kh(p + 2, w0, w1); }
    v128_t C[10];
    for (int v = 0; v < 10; v++) C[v] = kv(hC[v], hC[v + 1], W0, W1);
    v128_t axx = wasm_i32x4_splat(0), axy = axx, ayy = axx;
    for (int v = 1; v < 9; v++) {
        v128_t A = kv(hA[v], hA[v + 1], W0, W1), B = kv(hB[v], hB[v + 1], W0, W1);
        v128_t gxv = wasm_i16x8_shr(wasm_i16x8_sub(B, A), 3), gyv = wasm_i16x8_shr(wasm_i16x8_sub(C[v + 1], C[v - 1]), 3);
        T[v - 1] = C[v]; GX[v - 1] = gxv; GY[v - 1] = gyv;
        axx = wasm_i32x4_add(axx, wasm_i32x4_dot_i16x8(gxv, gxv)); axy = wasm_i32x4_add(axy, wasm_i32x4_dot_i16x8(gxv, gyv)); ayy = wasm_i32x4_add(ayy, wasm_i32x4_dot_i16x8(gyv, gyv));
    }
    double hxx = hsum4(axx) / 1024.0, hxy = hsum4(axy) / 1024.0, hyy = hsum4(ayy) / 1024.0;
    h[0] = hxx; h[1] = hxy; h[2] = hyy;
    h[3] = hxx * hyy - hxy * hxy;
    h[4] = 0.5 * (hxx + hyy) - sqrt(0.25 * (hxx - hyy) * (hxx - hyy) + hxy * hxy);
}
#if R5_ANY
typedef struct { double x0, y0; unsigned gen; int img; int ok[LEVELS]; double h[LEVELS][5]; v128_t T[LEVELS][8], GX[LEVELS][8], GY[LEVELS][8]; } KCache;
static KCache kc[MAX_TRACKS]; static unsigned kc_gen[2]; static KCache *kc_use, *kc_put;
static inline uint64_t kc_bits(double v) { uint64_t u; memcpy(&u, &v, 8); return u; }
static inline int kc_match(const KCache *c, int img, double x0, double y0) {  /* gen 0 never matches (kc_gen >= 1 once built) */
    return c->img == img && c->gen == kc_gen[img] && c->gen && kc_bits(c->x0) == kc_bits(x0) && kc_bits(c->y0) == kc_bits(y0);
}
static inline void kc_key(KCache *c, int img, double x0, double y0) {
    c->img = img; c->gen = kc_gen[img]; c->x0 = x0; c->y0 = y0; for (int L = 0; L < LEVELS; L++) c->ok[L] = 0;
}
#endif
#if R5_PRE
/* the forward templates klt_i(prev = img, x0, y0) would build (every in-bounds level; klt_i visits them all) */
static void klt_pre(int img, double x0, double y0, KCache *c) {
    kc_key(c, img, x0, y0);
    for (int L = LEVELS - 1; L >= 0; L--) {
        double s = 1.0 / (1 << L);
        int w = IMG_W >> L, h = IMG_H >> L;
        double px = x0 * s, py = y0 * s;
        if (px < 6 || py < 6 || px > w - 7 || py > h - 7) continue;
        klt_tmpl(pyr[img][L], w, px, py, c->T[L], c->GX[L], c->GY[L], c->h[L]); c->ok[L] = 1;
    }
}
#endif
static int klt_i(int prev, int cur, double x0, double y0, double gx, double gy, double *ox, double *oy) {
    gov_klt_cnt++;
    v128_t T[8], GX[8], GY[8];  /* locals as in r4 (kept in registers by SROA); the cache is copied in / out */
#if R5_ANY
    KCache *hit = kc_use && kc_match(kc_use, prev, x0, y0) ? kc_use : 0, *put = kc_put;
    if (put) kc_key(put, prev, x0, y0);
#endif
    double dx = gx - x0, dy = gy - y0, err = 1e9;"""
rep(old_head, new_head)

old_t = """        { /* template: 10x10 samples at (px - 4.5 + u, py - 4.5 + v); A: u 0..7, C: u 1..8, B: u 2..9 */
            double X = px - 4.5, Y = py - 4.5;
            int xi = (int)X, yi = (int)Y, f8 = (int)((X - xi) * 256 + 0.5), f15 = (int)((Y - yi) * 32767 + 0.5);
            const v128_t w0 = wasm_i16x8_splat((short)(256 - f8)), w1 = wasm_i16x8_splat((short)f8), W0 = wasm_i16x8_splat((short)(32767 - f15)), W1 = wasm_i16x8_splat((short)f15);
            v128_t hA[11], hB[11], hC[11];
            const uint8_t *p = I0 + yi * w + xi;
            for (int r = 0; r < 11; r++, p += w) { hA[r] = kh(p, w0, w1); hC[r] = kh(p + 1, w0, w1); hB[r] = kh(p + 2, w0, w1); }
            v128_t C[10];
            for (int v = 0; v < 10; v++) C[v] = kv(hC[v], hC[v + 1], W0, W1);
            v128_t axx = wasm_i32x4_splat(0), axy = axx, ayy = axx;
            for (int v = 1; v < 9; v++) {
                v128_t A = kv(hA[v], hA[v + 1], W0, W1), B = kv(hB[v], hB[v + 1], W0, W1);
                v128_t gxv = wasm_i16x8_shr(wasm_i16x8_sub(B, A), 3), gyv = wasm_i16x8_shr(wasm_i16x8_sub(C[v + 1], C[v - 1]), 3);
                T[v - 1] = C[v]; GX[v - 1] = gxv; GY[v - 1] = gyv;
                axx = wasm_i32x4_add(axx, wasm_i32x4_dot_i16x8(gxv, gxv)); axy = wasm_i32x4_add(axy, wasm_i32x4_dot_i16x8(gxv, gyv)); ayy = wasm_i32x4_add(ayy, wasm_i32x4_dot_i16x8(gyv, gyv));
            }
            double hxx = hsum4(axx) / 1024.0, hxy = hsum4(axy) / 1024.0, hyy = hsum4(ayy) / 1024.0;
            double det = hxx * hyy - hxy * hxy;
            double mineig = 0.5 * (hxx + hyy) - sqrt(0.25 * (hxx - hyy) * (hxx - hyy) + hxy * hxy);
            if (mineig < KLT_MIN_EIG * 64.0 || det <= 0) {"""
new_t = """        {
            double hh[5];
#if R5_ANY
            if (hit && hit->ok[L]) {
                for (int v = 0; v < 8; v++) { T[v] = hit->T[L][v]; GX[v] = hit->GX[L][v]; GY[v] = hit->GY[L][v]; }
                for (int j = 0; j < 5; j++) hh[j] = hit->h[L][j];
            } else
#endif
            {
                klt_tmpl(I0, w, px, py, T, GX, GY, hh);
#if R5_ANY
                if (put) {
                    for (int v = 0; v < 8; v++) { put->T[L][v] = T[v]; put->GX[L][v] = GX[v]; put->GY[L][v] = GY[v]; }
                    for (int j = 0; j < 5; j++) put->h[L][j] = hh[j];
                    put->ok[L] = 1;
                }
#endif
            }
            const double hxx = hh[0], hxy = hh[1], hyy = hh[2], det = hh[3], mineig = hh[4];
            if (mineig < KLT_MIN_EIG * 64.0 || det <= 0) {"""
rep(old_t, new_t)

# 2. track_all: forward call reads the cache, the FB (backward) call writes it
old_f = """        int ok = klt(prev, cur, t->x, t->y, gx, gy, &nx, &ny) && nx >= 0 && ny >= 0 && nx < IMG_W && ny < IMG_H;
        if (ok) { t->fx_ = nx - g0x; t->fy_ = ny - g0y; }
        if (!ok) ST(st_kfail++);"""
new_f = """#if R5_ANY
        kc_use = &kc[i];
#endif
        int ok = klt(prev, cur, t->x, t->y, gx, gy, &nx, &ny) && nx >= 0 && ny >= 0 && nx < IMG_W && ny < IMG_H;
#if R5_ANY
        kc_use = 0;
#endif
        if (ok) { t->fx_ = nx - g0x; t->fy_ = ny - g0y; }
        if (!ok) ST(st_kfail++);"""
rep(old_f, new_f)
old_b = """            ST(st_fb++);
            if (!klt(cur, prev, nx, ny, t->x, t->y, &bx, &by) || (bx - t->x) * (bx - t->x) + (by - t->y) * (by - t->y) > fbthr) { ok = 0; ST(st_fbrej++); }"""
new_b = """            ST(st_fb++);
#if R5_KC
            kc_put = &kc[i];
#endif
            int bok = klt(cur, prev, nx, ny, t->x, t->y, &bx, &by);
#if R5_KC
            kc_put = 0;
#endif
            if (!bok || (bx - t->x) * (bx - t->x) + (by - t->y) * (by - t->y) > fbthr) { ok = 0; ST(st_fbrej++); }"""
rep(old_b, new_b)

# 3. pyramid generation counter (both build_pyramid definitions)
old_p = "static void build_pyramid(const uint8_t *rgb, int which) {\n"
new_p = "static void build_pyramid(const uint8_t *rgb, int which) {\n#if R5_ANY\n    kc_gen[which]++;\n#endif\n"
rep(old_p, new_p, 2)
# kc_gen is declared after build_pyramid: forward-declare near pyr
rep("static uint8_t pyr[2][LEVELS][IMG_W * IMG_H];\n",
    "static uint8_t pyr[2][LEVELS][IMG_W * IMG_H];\n" + R5DEF + "static unsigned kc_gen[2];  /* r5-deadskip: pyramid generation per buffer (KLT template cache key) */\n")
s = s.replace("static KCache kc[MAX_TRACKS]; static unsigned kc_gen[2]; static KCache *kc_use, *kc_put;",
              "static KCache kc[MAX_TRACKS]; static KCache *kc_use, *kc_put;")

# 4. end of the active vision(): precompute before a predicted clone frame
old_e = """    if (gov_maptries > 0 && GOV_B - gov_used > GC_MAP) { map_relocalize(1); gov_maptries--; gov_used += GC_MAP; gov_mapdid = 1; }
#endif
}
#else
#ifndef ALT2"""
new_e = """    if (gov_maptries > 0 && GOV_B - gov_used > GC_MAP) { map_relocalize(1); gov_maptries--; gov_used += GC_MAP; gov_mapdid = 1; }
#endif
#if R5_PRE
    { /* predict next frame's clone test (same expressions as above, no side effects) */
#if AN_ACE
        double ld = an_ld; if (frames_since_clone == 0 && an_dn >= AN_DMIN) ld += AN_DA * (an_dsum / an_dn - ld);
        int ce = exp(ld) > AN_DTH ? AN_CEF : CLONE_EVERY;
#else
        int ce = GOV_VIS == 2 ? ALT2_CLONE : CLONE_EVERY;
#endif
        if (frames_since_clone + 1 >= ce)
            for (int i = 0; i < MAX_TRACKS; i++) { Track *t = &tracks[i]; if (t->alive && !kc_match(&kc[i], cur_pyr, t->x, t->y)) klt_pre(cur_pyr, t->x, t->y, &kc[i]); }
    }
#endif
}
#else
#ifndef ALT2"""
rep(old_e, new_e)
open(sys.argv[2], 'w', newline='\n').write(s)
print('ok')
