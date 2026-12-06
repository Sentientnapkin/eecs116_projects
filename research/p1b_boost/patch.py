"""python patch.py IN.c OUT.c : add the default-off conditional boost (BST_*) to the ta_g7_m3 source."""
import sys
s=open(sys.argv[1]).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(a,s.count(a))
    s=s.replace(a,b)
# 1 globals after KLT_ITERS
rep("#ifndef KLT_ITERS\n#define KLT_ITERS 5            /* per level */\n#endif\n",
"""#ifndef KLT_ITERS
#define KLT_ITERS 5            /* per level */
#endif
/* p1b_boost: conditional starved-frame boost, dormant unless a trigger fires (all default off) */
#ifndef BST_FLOOR
#define BST_FLOOR 0     /* trigger: live tracks (at frame start) < BST_FLOOR */
#endif
#ifndef BST_GYRO
#define BST_GYRO 0      /* trigger: |mean gyro| of the frame > BST_GYRO mrad/s (integer) */
#endif
#ifndef BST_HOLD
#define BST_HOLD 6      /* frames the boost stays on after the last trigger */
#endif
#ifndef BST_DET
#define BST_DET 1.0     /* action: detect min score multiplier while boosted */
#endif
#ifndef BST_L3
#define BST_L3 0        /* action: extra coarse pyramid level (80x60) in KLT while boosted */
#endif
#ifndef BST_ITERS
#define BST_ITERS 0     /* action: extra KLT iterations per level while boosted */
#endif
#ifndef BST_LVP
#define BST_LVP 0       /* action: A2 periodic re-anchor period while boosted (0 = unchanged) */
#endif
#ifndef BST_STATS
#define BST_STATS 0
#endif
static int bst_on, bst_hold, pyr2_ok[2];
""")
# 2 pyr array
rep("static uint8_t pyr[2][LEVELS][IMG_W * IMG_H];","static uint8_t pyr[2][LEVELS + BST_L3][IMG_W * IMG_H];")
# 3 build_pyramid level 2 (F_PYR variant)
old="""                wasm_v128_store64_lane(d + y * w + x, wasm_u8x16_narrow_i16x8(sum, sum), 0);
            }
        }
    }
}
#else
static void build_pyramid"""
new="""                wasm_v128_store64_lane(d + y * w + x, wasm_u8x16_narrow_i16x8(sum, sum), 0);
            }
        }
    }
#if BST_L3
    pyr2_ok[which] = 0;
    if (bst_on) {
        const int w = IMG_W >> LEVELS, h = IMG_H >> LEVELS, ws = IMG_W >> (LEVELS - 1);
        const uint8_t *s = pyr[which][LEVELS - 1];
        uint8_t *d = pyr[which][LEVELS];
        for (int y = 0; y < h; y++) {
            const uint8_t *r0 = s + 2 * y * ws, *r1 = r0 + ws;
            for (int x = 0; x < w; x += 8) {
                v128_t sum = wasm_i16x8_add(wasm_u16x8_extadd_pairwise_u8x16(wasm_v128_load(r0 + 2 * x)), wasm_u16x8_extadd_pairwise_u8x16(wasm_v128_load(r1 + 2 * x)));
                sum = wasm_u16x8_shr(wasm_i16x8_add(sum, two), 2);
                wasm_v128_store64_lane(d + y * w + x, wasm_u8x16_narrow_i16x8(sum, sum), 0);
            }
        }
        pyr2_ok[which] = 1;
    }
#endif
}
#else
static void build_pyramid"""
rep(old,new)
# 4 klt_i
i=s.index("static int klt_i(")
j=s.index("#define klt klt_i")
b=s[i:j]
assert b.count("for (int L = LEVELS - 1; L >= 0; L--)")==1 and b.count("it < KLT_ITERS")==1
b=b.replace("for (int L = LEVELS - 1; L >= 0; L--)","for (int L = (BST_L3 && bst_on && pyr2_ok[prev] && pyr2_ok[cur]) ? LEVELS : LEVELS - 1; L >= 0; L--)")
b=b.replace("it < KLT_ITERS","it < KLT_ITERS + (bst_on ? BST_ITERS : 0)")
s=s[:i]+b+s[j:]
# 5 detect threshold
rep("        double best = DETECT_MIN_SCORE;\n        int bx = -1, by = -1;","        double best = bst_on ? DETECT_MIN_SCORE * BST_DET : DETECT_MIN_SCORE;\n        int bx = -1, by = -1;")
# 6 A2 period
rep("tc_frame - tc_last_fire >= LV_PERIOD) fire = 6;","tc_frame - tc_last_fire >= (bst_on && BST_LVP ? BST_LVP : LV_PERIOD)) fire = 6;")
rep("tc_frame - tc_last_fire > TC_GAP && lc_applied","tc_frame - tc_last_fire > (bst_on && BST_LVP ? BST_LVP - 1 : TC_GAP) && lc_applied")
# 7 trigger
rep("    tc_rows = 0;\n    vision(frame);\n","""    tc_rows = 0;
#if BST_FLOOR > 0 || BST_GYRO > 0 || BST_STATS
    { int live = 0; for (int i = 0; i < MAX_TRACKS; i++) live += tracks[i].alive;
      double gn = sqrt(gm_frame[0] * gm_frame[0] + gm_frame[1] * gm_frame[1] + gm_frame[2] * gm_frame[2]);
      int trig = (BST_FLOOR > 0 && live < BST_FLOOR) || (BST_GYRO > 0 && gn * 1000.0 > BST_GYRO);
      if (trig) bst_hold = BST_HOLD; else if (bst_hold > 0) bst_hold--;
      bst_on = bst_hold > 0;
#if BST_STATS
      { static long nf, non, nt, l20, l25, l30, l35, g1, g2, g3; nf++; non += bst_on; nt += trig; l20 += live < 20; l25 += live < 25; l30 += live < 30; l35 += live < 35; g1 += gn > 1; g2 += gn > 2; g3 += gn > 3;
        if (nf % 20 == 0) fprintf(stderr, "BST nf=%ld on=%ld trig=%ld l20=%ld l25=%ld l30=%ld l35=%ld g1=%ld g2=%ld g3=%ld\\n", nf, non, nt, l20, l25, l30, l35, g1, g2, g3); } /* cumulative */
#endif
    }
#endif
    vision(frame);
""")
open(sys.argv[2],'w').write(s)
