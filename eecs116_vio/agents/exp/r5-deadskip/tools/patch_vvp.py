"""patch_vvp.py IN.c OUT.c : r4-vscexact, bit-exact cuts in the frame-0 vanishing-point code of snace_vsc (vvp_update).
R4_VVP (default 1): vvp_inl() over structure-of-arrays doubles with f64x2 (two points per step; the same IEEE ops per
  point as the scalar code: mul, sub, add, sqrt, abs, compare), plus an early exit once the count can no longer exceed
  nbest (the hypothesis loop only uses the count in `c > nbest`, so any return value <= nbest gives the same result).
R4_SOB (default 1): the Sobel pre-filter of the candidate scan as i16x8 integer SIMD over 8 sample pixels (exact integer
  arithmetic); pixels that pass abs(gx)+abs(gy) >= VVP_GMIN run the unchanged scalar body, in the same raster order."""
import sys
s = open(sys.argv[1]).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# 1. SoA copies + SIMD vvp_inl with early exit
rep('''static float vvp_l[VVP_NMAX][3], vvp_p[VVP_NMAX][4]; /* line (|l_xy| = 1); point xn, yn and direction dx, dy */
''', '''static float vvp_l[VVP_NMAX][3], vvp_p[VVP_NMAX][4]; /* line (|l_xy| = 1); point xn, yn and direction dx, dy */
#ifndef R4_VVP
#define R4_VVP 1  /* r4-vscexact: f64x2 vvp_inl over SoA doubles + early exit (bit-identical) */
#endif
#ifndef R4_SOB
#define R4_SOB 1  /* r4-vscexact: i16x8 Sobel pre-filter in vvp_update's candidate scan (bit-identical) */
#endif
#if R4_VVP
/* (double) of the stored floats: the scalar code promotes vvp_p[i][k] to double in the same expressions */
static double vvp_xs[VVP_NMAX + 2], vvp_ys[VVP_NMAX + 2], vvp_dxs[VVP_NMAX + 2], vvp_dys[VVP_NMAX + 2];
static int vvp_inl_b(const double *u, int n, double tol, int nbest) {
    const v128_t U0 = wasm_f64x2_splat(u[0]), U1 = wasm_f64x2_splat(u[1]), U2 = wasm_f64x2_splat(u[2]);
    const v128_t T = wasm_f64x2_splat(tol), E = wasm_f64x2_splat(1e-12);
    int c = 0, i = 0;
    for (; i + 16 <= n; i += 16) {
        v128_t cnt = wasm_i64x2_splat(0);
        for (int t = 0; t < 16; t += 2) {
            const v128_t x = wasm_v128_load(vvp_xs + i + t), y = wasm_v128_load(vvp_ys + i + t);
            const v128_t dx = wasm_v128_load(vvp_dxs + i + t), dy = wasm_v128_load(vvp_dys + i + t);
            const v128_t wx = wasm_f64x2_sub(U0, wasm_f64x2_mul(x, U2)), wy = wasm_f64x2_sub(U1, wasm_f64x2_mul(y, U2));
            const v128_t wn = wasm_f64x2_sqrt(wasm_f64x2_add(wasm_f64x2_mul(wx, wx), wasm_f64x2_mul(wy, wy)));
            const v128_t in = wasm_f64x2_lt(wasm_f64x2_abs(wasm_f64x2_sub(wasm_f64x2_mul(wx, dy), wasm_f64x2_mul(wy, dx))), wasm_f64x2_mul(T, wn));
            cnt = wasm_i64x2_sub(cnt, wasm_v128_andnot(in, wasm_f64x2_lt(wn, E))); /* counted iff in && !(wn < 1e-12) */
        }
        c += (int)(wasm_i64x2_extract_lane(cnt, 0) + wasm_i64x2_extract_lane(cnt, 1));
        if (c + (n - i - 16) <= nbest) return c; /* cannot exceed nbest any more */
    }
    for (; i < n; i++) {
        double wx = u[0] - vvp_p[i][0] * u[2], wy = u[1] - vvp_p[i][1] * u[2], wn = sqrt(wx * wx + wy * wy);
        if (wn < 1e-12) continue;
        if (fabs(wx * vvp_p[i][3] - wy * vvp_p[i][2]) < tol * wn) c++;
    }
    return c;
}
#endif
''')
rep('''        int c = vvp_inl(u, n, stol);
''', '''#if R4_VVP
        int c = vvp_inl_b(u, n, stol, nbest);
#else
        int c = vvp_inl(u, n, stol);
#endif
''')

# 2. candidate scan: the per-pixel body as a macro (continue -> break out of do/while), SIMD pre-filter
body_old = '''    for (int y = 2; y < h - 2 && n < VVP_NMAX; y += 2)
        for (int x = 2; x < w - 2 && n < VVP_NMAX; x += 2) {
            const uint8_t *q = I + y * w + x;
            int gx = (q[-w + 1] + 2 * q[1] + q[w + 1]) - (q[-w - 1] + 2 * q[-1] + q[w - 1]);
            int gy = (q[w - 1] + 2 * q[w] + q[w + 1]) - (q[-w - 1] + 2 * q[-w] + q[-w + 1]);
            if (abs(gx) + abs(gy) < VVP_GMIN) continue;
            double gn = sqrt((double)gx * gx + (double)gy * gy), dx = -gy / gn, dy = gx / gn; /* edge direction */
            double xn = (2.0 * x - cx) / fx, yn = (2.0 * y - cy) / fy;
            double wx = u0[0] - xn * u0[2], wy = u0[1] - yn * u0[2], wn = sqrt(wx * wx + wy * wy);
            if (wn < 1e-12 || fabs(wx * dx + wy * dy) < cpre * wn) continue; /* not roughly towards the predicted VP */
            vvp_p[n][0] = (float)xn; vvp_p[n][1] = (float)yn; vvp_p[n][2] = (float)dx; vvp_p[n][3] = (float)dy;
            vvp_l[n][0] = (float)(-dy); vvp_l[n][1] = (float)dx; vvp_l[n][2] = (float)(xn * dy - yn * dx);
            n++;
        }
'''
cand = '''do {
            const uint8_t *q = I + y * w + x;
            int gx = (q[-w + 1] + 2 * q[1] + q[w + 1]) - (q[-w - 1] + 2 * q[-1] + q[w - 1]);
            int gy = (q[w - 1] + 2 * q[w] + q[w + 1]) - (q[-w - 1] + 2 * q[-w] + q[-w + 1]);
            if (abs(gx) + abs(gy) < VVP_GMIN) break;
            double gn = sqrt((double)gx * gx + (double)gy * gy), dx = -gy / gn, dy = gx / gn;
            double xn = (2.0 * x - cx) / fx, yn = (2.0 * y - cy) / fy;
            double wx = u0[0] - xn * u0[2], wy = u0[1] - yn * u0[2], wn = sqrt(wx * wx + wy * wy);
            if (wn < 1e-12 || fabs(wx * dx + wy * dy) < cpre * wn) break;
            vvp_p[n][0] = (float)xn; vvp_p[n][1] = (float)yn; vvp_p[n][2] = (float)dx; vvp_p[n][3] = (float)dy;
            vvp_l[n][0] = (float)(-dy); vvp_l[n][1] = (float)dx; vvp_l[n][2] = (float)(xn * dy - yn * dx);
            VVP_SOA(n);
            n++;
        } while (0)'''
macro = cand.replace('\n', ' \\\n')
rep(body_old, '''#if R4_VVP
#define VVP_SOA(n) (vvp_xs[n] = vvp_p[n][0], vvp_ys[n] = vvp_p[n][1], vvp_dxs[n] = vvp_p[n][2], vvp_dys[n] = vvp_p[n][3])
#else
#define VVP_SOA(n) ((void)0)
#endif
#define VVP_CAND(x, y) ''' + macro + '''
#if R4_SOB
    for (int y = 2; y < h - 2 && n < VVP_NMAX; y += 2) {
        const uint8_t *r0 = I + (y - 1) * w, *r1 = I + y * w, *r2 = I + (y + 1) * w;
        const v128_t m8 = wasm_i16x8_splat(0xff), gmin = wasm_i16x8_splat(VVP_GMIN);
        int x = 2;
        for (; x + 14 < w - 2 && n < VVP_NMAX; x += 16) { /* sample pixels x, x+2, ..., x+14 (lane k = pixel x+2k) */
            const v128_t a0 = wasm_v128_load(r0 + x - 1), a1 = wasm_v128_load(r1 + x - 1), a2 = wasm_v128_load(r2 + x - 1);
            const v128_t b0 = wasm_v128_load(r0 + x + 1), b1 = wasm_v128_load(r1 + x + 1), b2 = wasm_v128_load(r2 + x + 1);
            const v128_t L0 = wasm_v128_and(a0, m8), L1 = wasm_v128_and(a1, m8), L2 = wasm_v128_and(a2, m8); /* column x+2k-1 */
            const v128_t C0 = wasm_u16x8_shr(a0, 8), C2 = wasm_u16x8_shr(a2, 8);                            /* column x+2k */
            const v128_t R0 = wasm_v128_and(b0, m8), R1 = wasm_v128_and(b1, m8), R2 = wasm_v128_and(b2, m8); /* column x+2k+1 */
            const v128_t gx = wasm_i16x8_sub(wasm_i16x8_add(wasm_i16x8_add(R0, wasm_i16x8_shl(R1, 1)), R2),
                                             wasm_i16x8_add(wasm_i16x8_add(L0, wasm_i16x8_shl(L1, 1)), L2));
            const v128_t gy = wasm_i16x8_sub(wasm_i16x8_add(wasm_i16x8_add(L2, wasm_i16x8_shl(C2, 1)), R2),
                                             wasm_i16x8_add(wasm_i16x8_add(L0, wasm_i16x8_shl(C0, 1)), R0));
            unsigned bits = wasm_i16x8_bitmask(wasm_i16x8_ge(wasm_i16x8_add(wasm_i16x8_abs(gx), wasm_i16x8_abs(gy)), gmin));
            while (bits && n < VVP_NMAX) {
                const int xk = x + 2 * __builtin_ctz(bits);
                bits &= bits - 1;
                { const int x = xk; VVP_CAND(x, y); }
            }
        }
        for (; x < w - 2 && n < VVP_NMAX; x += 2) VVP_CAND(x, y);
    }
#else
    for (int y = 2; y < h - 2 && n < VVP_NMAX; y += 2)
        for (int x = 2; x < w - 2 && n < VVP_NMAX; x += 2) VVP_CAND(x, y);
#endif
''')
open(sys.argv[2], 'w', newline='\n').write(s)
print('patched', sys.argv[2])
