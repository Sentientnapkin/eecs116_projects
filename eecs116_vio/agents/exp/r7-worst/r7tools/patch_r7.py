"""patch_r7.py r6x.c r7.c : r7-worst switches. With every R7_* switch at its default the program equals r6x.c (= r5kc).

R7_FG (0 off): scene gate. Mean squared image gradient of level 0 (every R7_FGS-th pixel, frames 1..R7_FGN), latched at frame
  R7_FGN: r7_fg = mean > R7_FGTH. While r7_fg (a high-texture, forest-like scene):
    periodic net re-anchor (fire 6) every R7_F_PERIOD frames (min gap R7_F_GAP), sigma x R7_F_PSCALE / LV_PSCALE,
    body axes x R7_F_LVXY (x, y) and x R7_F_LVZ (z) on the periodic re-anchor sigma.
  R7_FGDBG 1: stderr line "R7G <mean>" at the latch frame (calibration builds only).
MOVE_TILT_STD is already a -D switch in r6x.c (tilt sigma of in-flight starts).
"""
import sys
s = open(sys.argv[1]).read()
def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (old, s.count(old))
    s = s.replace(old, new)
hdr = """#ifndef R7_FG
#define R7_FG 0
#endif
#ifndef R7_FGN
#define R7_FGN 10
#endif
#ifndef R7_FGS
#define R7_FGS 8
#endif
#ifndef R7_FGTH
#define R7_FGTH 120.0
#endif
#ifndef R7_FGC
#define R7_FGC 0.35
#endif
#ifndef R7_FGDBG
#define R7_FGDBG 0
#endif
#ifndef R7_F_PERIOD
#define R7_F_PERIOD LV_PERIOD
#endif
#ifndef R7_F_GAP
#define R7_F_GAP TC_GAP
#endif
#ifndef R7_F_PSCALE
#define R7_F_PSCALE LV_PSCALE
#endif
#ifndef R7_F_LVZ
#define R7_F_LVZ 1.0
#endif
#ifndef R7_F_LVXY
#define R7_F_LVXY 1.0
#endif
static int r7_fg, r7_fgn; static double r7_fgsum, r7_fgc;
#if R7_FG
#define R7_LVP (r7_fg ? R7_F_PERIOD : LV_PERIOD)
#define R7_TCG (r7_fg ? R7_F_GAP : TC_GAP)
#define R7_LVS (r7_fg ? R7_F_PSCALE : LV_PSCALE)
#else
#define R7_LVP LV_PERIOD
#define R7_TCG TC_GAP
#define R7_LVS LV_PSCALE
#endif
"""
s = hdr + s
rep("    if (tc_nanch < TC_MAXANCH && tc_frame - tc_last_fire > TC_GAP && lc_applied && lc_next >= 6) {",
    "    if (tc_nanch < TC_MAXANCH && tc_frame - tc_last_fire > R7_TCG && lc_applied && lc_next >= 6) {")
rep("tt >= TC_T0 && tc_frame - tc_last_fire >= LV_PERIOD) fire = 6;", "tt >= TC_T0 && tc_frame - tc_last_fire >= R7_LVP) fire = 6;")
rep("        tc_lcscale = (float)(tc_fire == 6 ? LV_PSCALE : TC_RE_SCALE);", "        tc_lcscale = (float)(tc_fire == 6 ? R7_LVS : TC_RE_SCALE);")
rep("        sd[i] = s < fl ? fl : s; mu[i] = lc_out[6 + i];\n",
    "#if R7_FG\n        if (r6_f6 && r7_fg) s *= (i == 2 ? R7_F_LVZ : R7_F_LVXY);\n#endif\n        sd[i] = s < fl ? fl : s; mu[i] = lc_out[6 + i];\n")
# gate statistics after vision() of steps 1..R7_FGN, on the RGB frame (probe.c image_stats, subsampled: rows every R7_FGS,
# every 2nd pixel): green chroma G/(R+G+B) and green-channel horizontal neighbour difference^2 ("grad2"). Forest-like = both high.
rep("    tc_rows = 0;\n    vision(frame);\n",
    "    tc_rows = 0;\n    vision(frame);\n"
    "#if R7_FG\n    if (r7_fgn < R7_FGN) {\n        uint32_t sg = 0, sa = 0; uint64_t e = 0; int np = 0;\n"
    "        for (int y = 4; y < IMG_H; y += R7_FGS) { const uint8_t *row = frame + y * IMG_W * 3;\n"
    "            for (int x = 0; x < IMG_W - 2; x += 2) { const uint8_t *q = row + 3 * x; int d = (int)q[4] - (int)q[1]; sg += q[1]; sa += q[0] + q[1] + q[2]; e += (uint32_t)(d * d); np++; } }\n"
    "        r7_fgsum += (double)e / np; r7_fgc += (double)sg / (sa + 1.0); r7_fgn++;\n"
    "        if (r7_fgn == R7_FGN) { r7_fg = r7_fgsum / R7_FGN > R7_FGTH && r7_fgc / R7_FGN > R7_FGC;\n"
    "#if R7_FGDBG\n            fprintf(stderr, \"R7G %.2f %.4f %d" + chr(92) + "n\", r7_fgsum / R7_FGN, r7_fgc / R7_FGN, r7_fg);\n#endif\n#if R7_FGDBG == 2\n            __builtin_trap(); /* calibration only: stop the episode */\n#endif\n        }\n    }\n#endif\n")
# R7_TG: gyro-gated tilt inflation for in-flight starts (the specific-force alignment of initialize() is wrong by the
# drone's true tilt when it accelerates; gyro rms of the first R7_TT s predicts it, AUC 0.94 for > 15 deg locally)
s = s.replace("static int r7_fg, r7_fgn; static double r7_fgsum, r7_fgc;\n",
              "static int r7_fg, r7_fgn; static double r7_fgsum, r7_fgc;\n"
              "#ifndef R7_TG\n#define R7_TG 0.0\n#endif\n#ifndef R7_TT\n#define R7_TT 0.5\n#endif\n#ifndef R7_TS\n#define R7_TS 0.35\n#endif\n"
              "static double r7_gs; static int r7_gn, r7_tdone;\n", 1)
rep("    if (imu_count) imu_measurements(imu, imu_count);\n#if TC_RAD",
    "    if (imu_count) imu_measurements(imu, imu_count);\n"
    "    if (R7_TG > 0 && !r7_tdone) {\n"
    "        for (int r = 0; r < imu_count; r++) { const double *w = imu + 7 * r + 4; r7_gs += w[0] * w[0] + w[1] * w[1] + w[2] * w[2]; r7_gn++; }\n"
    "        if (last_t - t_start >= R7_TT) {\n"
    "            r7_tdone = 1;\n"
    "            if (moving && r7_gn > 0 && sqrt(r7_gs / r7_gn) > R7_TG) {\n"
    "                double d = R7_TS * R7_TS - MOVE_TILT_STD * MOVE_TILT_STD;\n"
    "                if (d > 0) for (int i = 0; i < 2; i++) { Pm[(TH + i) * MAXD + TH + i] += d; Pm[(TH + i) * MAXD + TH0 + i] += d; Pm[(TH0 + i) * MAXD + TH + i] += d; Pm[(TH0 + i) * MAXD + TH0 + i] += d; }\n"
    "            }\n        }\n    }\n#if TC_RAD")
# reset at initialisation
rep("        initialize(imu, imu_count, t);\n        tc_reset();\n", "        initialize(imu, imu_count, t);\n        tc_reset();\n        r7_fg = 0; r7_fgn = 0; r7_fgsum = 0; r7_fgc = 0; r7_gs = 0; r7_gn = 0; r7_tdone = 0;\n")
open(sys.argv[2], "w", newline="\n").write(s)
print("ok")
