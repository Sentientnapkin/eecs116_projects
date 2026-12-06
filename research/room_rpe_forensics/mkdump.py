s=open('../p1a_spikes/srcs/cal40_r0.c').read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)>=1,(a,s.count(a)); print(s.count(a)); s=s.replace(a,b,1)
rep('static int tc_att, tc_used, tc_gate, tc_tri; static double tc_nis;',
 'static int tc_att, tc_used, tc_gate, tc_tri; static double tc_nis;\nstatic double dg_nis, dg_dof; static int dg_n, dg_gate; static long kd_calls, kd_fail, kd_err, kd_bound, kd_nonconv, kd_iters; static double kd_shift, kd_shiftmax, kd_errsum;')
rep('    if (m2 > gate) { ST(st_ugate++); return 0; }\n    }\n#if F_REUSE',
 '    dg_nis += m2; dg_dof += k; dg_n++; if (m2 > gate) { dg_gate++; ST(st_ugate++); return 0; }\n    }\n#if F_REUSE')
# klt instrumentation (double version)
rep('    double dx = gx - x0, dy = gy - y0, err = 1e9;\n    for (int L = LEVELS - 1; L >= 0; L--) {',
    '    double dx = gx - x0, dy = gy - y0, err = 1e9; int kd_conv = 0; kd_calls++;\n    for (int L = LEVELS - 1; L >= 0; L--) {')
rep('            if (L == 0) return 0;\n            continue;\n        }\n        double hxx',
    '            if (L == 0) { kd_fail++; kd_bound++; return 0; }\n            continue;\n        }\n        double hxx')
rep('            if (L == 0) return 0;\n            dx = ddx / s; dy = ddy / s;\n            continue;',
    '            if (L == 0) { kd_fail++; return 0; }\n            dx = ddx / s; dy = ddy / s;\n            continue;')
rep('                if (L == 0) return 0;\n                break;',
    '                if (L == 0) { kd_fail++; kd_bound++; return 0; }\n                break;')
rep('            err = esum / KLT_N;', '            err = esum / KLT_N; kd_iters++; kd_conv = 0;')
rep('            if (ux * ux + uy * uy < eps * eps) break;', '            if (ux * ux + uy * uy < eps * eps) { if (L == 0) kd_conv = 1; break; }')
rep('    if (err > KLT_MAX_ERR) return 0;\n    *ox = x0 + dx; *oy = y0 + dy;\n    return 1;',
    '    if (err > KLT_MAX_ERR) { kd_fail++; kd_err++; return 0; }\n    if (!kd_conv) kd_nonconv++;\n    { double sh = sqrt((x0 + dx - gx) * (x0 + dx - gx) + (y0 + dy - gy) * (y0 + dy - gy)); kd_shift += sh; if (sh > kd_shiftmax) kd_shiftmax = sh; kd_errsum += err; }\n    *ox = x0 + dx; *oy = y0 + dy;\n    return 1;')
# D line
rep('    write_state(out);\n#if HARDEN\n    hz_out_guard(out);\n#endif\n    if (GATE_DEBUG == 2)',
'''    write_state(out);
    { int live = 0; for (int i = 0; i < MAX_TRACKS; i++) live += tracks[i].alive;
      double wm = 0; for (int r = 0; r < imu_count; r++) { const double *g = imu + 7 * r + 4; wm += sqrt(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]); } if (imu_count) wm /= imu_count;
      fprintf(stderr, "D %d %.4f %d %d %d %d %d %d %.3f %.1f %d %d %ld %ld %ld %ld %ld %ld %.3f %.3f %.3f", frame_no, wm, live, nlost, (int)(gov_used / 1000), gov_nb, tc_rows, gov_units, dg_nis, dg_dof, dg_n, dg_gate,
              kd_calls, kd_fail, kd_err, kd_bound, kd_nonconv, kd_iters, kd_shift, kd_shiftmax, kd_errsum);
      fprintf(stderr, " %d %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f", tc_att, tc_tri, tc_gate, sqrt(Pm[(P)*MAXD+P]), sqrt(Pm[(P+1)*MAXD+P+1]), sqrt(Pm[(P+2)*MAXD+P+2]), sqrt(Pm[(V)*MAXD+V]), sqrt(Pm[(V+1)*MAXD+V+1]), sqrt(Pm[(V+2)*MAXD+V+2]), sqrt(Pm[0]), sqrt(Pm[MAXD+1]), sqrt(Pm[2*MAXD+2]), bg[0], bg[1], bg[2], sqrt(Pm[(BG)*MAXD+BG]));
      for (int i = 0; i < 13; i++) fprintf(stderr, " %.6g", out[i]);
      fprintf(stderr, "\\n");
      dg_nis = dg_dof = 0; dg_n = dg_gate = 0; kd_calls = kd_fail = kd_err = kd_bound = kd_nonconv = kd_iters = 0; kd_shift = kd_shiftmax = kd_errsum = 0; }
    if (GATE_DEBUG == 2)''')

i0=s.index('static int klt_i('); i1=s.index('#define klt klt_i')
b=s[i0:i1]
b=b.replace('double dx = gx - x0, dy = gy - y0, err = 1e9;','double dx = gx - x0, dy = gy - y0, err = 1e9; int kd_conv = 0; kd_calls++;',1)
b=b.replace('            if (L == 0) return 0;\n            continue;','            if (L == 0) { kd_fail++; kd_bound++; return 0; }\n            continue;',1)
b=b.replace('                if (L == 0) return 0;\n                dx = ddx / s; dy = ddy / s;','                if (L == 0) { kd_fail++; return 0; }\n                dx = ddx / s; dy = ddy / s;',1)
b=b.replace('                    if (L == 0) return 0;\n                    break;','                    if (L == 0) { kd_fail++; kd_bound++; return 0; }\n                    break;',1)
b=b.replace('                err = hsum4(ea) / (16.0 * 64.0);','                err = hsum4(ea) / (16.0 * 64.0); kd_iters++; kd_conv = 0;',1)
b=b.replace('                if (ux * ux + uy * uy < eps * eps) break;','                if (ux * ux + uy * uy < eps * eps) { if (L == 0) kd_conv = 1; break; }',1)
b=b.replace('    if (err > KLT_IMAXERR) return 0;\n    *ox','    if (err > KLT_IMAXERR) { kd_fail++; kd_err++; return 0; }\n    if (!kd_conv) kd_nonconv++;\n    { double sh = sqrt((x0 + dx - gx) * (x0 + dx - gx) + (y0 + dy - gy) * (y0 + dy - gy)); kd_shift += sh; if (sh > kd_shiftmax) kd_shiftmax = sh; kd_errsum += err; }\n    *ox',1)
assert b.count('kd_')>=10, b.count('kd_')
s=s[:i0]+b+s[i1:]

rep('    double q_th = GYRO_NOISE * GYRO_NOISE * cp_q, q_v = ACCEL_NOISE * ACCEL_NOISE * cp_q;',
    '    double rf_gs = 1.0; if (RF_GN > 0) { double wn = sqrt(omega[0]*omega[0]+omega[1]*omega[1]+omega[2]*omega[2]); rf_gs = 1.0 + RF_GN * wn; }\n    double q_th = GYRO_NOISE * GYRO_NOISE * rf_gs * rf_gs * cp_q, q_v = ACCEL_NOISE * ACCEL_NOISE * cp_q;')
rep('#define GYRO_NOISE 0.07 ','#ifndef RF_GN\n#define RF_GN 0.0\n#endif\n#ifndef RF_DUMP\n#define RF_DUMP 0\n#endif\n#define GYRO_NOISE 0.07 ')
rep('    { int live = 0; for (int i = 0; i < MAX_TRACKS; i++) live += tracks[i].alive;\n      double wm','#if RF_DUMP\n    { int live = 0; for (int i = 0; i < MAX_TRACKS; i++) live += tracks[i].alive;\n      double wm')
rep('kd_shift = kd_shiftmax = kd_errsum = 0; }\n','kd_shift = kd_shiftmax = kd_errsum = 0; }\n#endif\n')

rep('#define KLT_MIN_EIG 2.0 ','#ifndef KLT_MIN_EIG\n#define KLT_MIN_EIG 2.0\n#endif\n#define KLT_MIN_EIG_UNUSED 2.0 ')

rep('        double best = DETECT_MIN_SCORE;\n        int bx = -1, by = -1;','        double best = (RF_LIVE > 0 && nfree > MAX_TRACKS - RF_LIVE) ? RF_DLO : DETECT_MIN_SCORE;\n        int bx = -1, by = -1;')
rep('#ifndef RF_GN\n','#ifndef RF_LIVE\n#define RF_LIVE 0   /* low-texture detection: when live tracks < RF_LIVE use threshold RF_DLO */\n#endif\n#ifndef RF_DLO\n#define RF_DLO 100.0\n#endif\n#ifndef RF_GN\n')
open('dump.c','w').write(s)
