"""mk_or.py SRC OUT.c : insert the stage1 oracle harness + hooks into snace_vsc solution.c (OR=0 -> unchanged behaviour)."""
import sys, os
src, out = sys.argv[1], sys.argv[2]
HERE = '/data/backups/rganapa/Sebastian/eecs116_projects/research/p3_slam/'
s = open(src).read(); B = open(HERE + 'or_block4.c').read()
def rep(a, b, cnt=1, within=None):
    global s
    if within:
        i = s.index(within); j = s.index('\n}\n', i); seg = s[i:j]
        assert seg.count(a) == cnt, (a, seg.count(a)); s = s[:i] + seg.replace(a, b) + s[j:]
    else:
        assert s.count(a) == cnt, (a, s.count(a)); s = s.replace(a, b)
D = {'OR': 0, 'OR_TAB': '"' + os.environ.get('P3TAB', HERE + 'data_forest/or_tab.bin') + '"', 'OR_SEED': 1, 'OR_VEL': 0.1, 'OR_VEL_ON': 0, 'OR_VEL_EV': 2, 'OR_VEL_T0': 0,
     'OR_COR': 0, 'OR_COR_PX': 0.0, 'OR_COR_REJ': 1e9, 'OR_COR_DROP': 0, 'A2LOG': 0, 'OR_BG_ON': 0, 'OR_BG': 0.003, 'OR_BA_ON': 0, 'OR_BA': 0.03, 'OR_ORI': 0, 'OR_ORI_S': 0.003, 'OR_PRUNE': 0, 'OR_PRUNE_D': 25.0, 'OR_PRUNE_R': 0.1, 'OR_SLAM': 0, 'OR_DIAG': 0, 'OR_SLAM_K': 12, 'OR_SLAM_TTL': 300, 'OR_SLAM_NS': 0.05, 'OR_SLAM_PX': 0.5, 'OR_SLAM_GATE': 8.0, 'OR_SLAM_SL': 0.0, 'OR_SLAM_SLR': 0.0, 'OR_SLAM_MINOBS': 5, 'OR_SLAM_DMIN': 3.0, 'OR_SLAM_DMAX': 40.0, 'OR_SLAM_PAR': 0.15, 'OR_SLAM_SEP': 60.0}
top = ''.join('#ifndef %s\n#define %s %s\n#endif\n' % (k, k, v) for k, v in D.items())
top += '#if OR\nstatic int or_k = -1, or_i = -1, or_cfr[1024], or_kK = -1; static double or_gK = 0;\n#endif\n'
rep('#include <wasm_simd128.h>\n', '#include <wasm_simd128.h>\n' + top)
rep('    clones[nclones].id = clone_counter++;\n', '    clones[nclones].id = clone_counter++;\n#if OR\n    or_cfr[clones[nclones].id & 1023] = or_k;\n#endif\n')
FR = 'static int feature_rows(const Obs *o_in, int *nrows) {'
rep('static void lc_apply(void) {', B + 'static void lc_apply(void) {')
rep('    if (o.n < min_obs) return 0;\n    double pf[3];\n    tc_att++;\n',
    '    if (o.n < min_obs) return 0;\n    double pf[3];\n    tc_att++;\n#if OR && OR_SLAM\n    or_slam_new(&o, ci);\n#endif\n#if OR && OR_COR\n    if (or_feat(&o, ci) < 0) return 0;\n#endif\n#if OR && OR_PRUNE\n    if (or_prune(&o, ci) < 0) return 0;\n#endif\n', within=FR)
rep('            memcpy(lc_R5, lc_Rc, sizeof lc_R5); memcpy(lc_V5, lc_Vi, sizeof lc_V5);\n', '            memcpy(lc_R5, lc_Rc, sizeof lc_R5); memcpy(lc_V5, lc_Vi, sizeof lc_V5);\n#if OR\n            or_kK = or_k; or_gK = sqrt(omega[0]*omega[0]+omega[1]*omega[1]+omega[2]*omega[2]);\n#endif\n')
rep('#if VKC\n    {\n        double vb[3]; m3tvec(lc_Rf5, vk_nom, vb);', '''#if OR && A2LOG
    if (or_i >= 0) { double Rk[9], vk[3], vb[3]; or_gt(or_kK, Rk, 0, vk); m3tvec(Rk, vk, vb);
        fprintf(stderr, "A2L %d %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\\n", or_kK, or_k, tc_nanch, vb[0], vb[1], vb[2], mu[0], mu[1], mu[2], sd[0], sd[1], sd[2], or_gK); }
#endif
#if VKC
    {
        double vb[3]; m3tvec(lc_Rf5, vk_nom, vb);''')
ST = 'int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {'
rep('        initialize(imu, imu_count, t);\n', '        initialize(imu, imu_count, t);\n#if OR\n        or_init(imu, imu_count);\n#endif\n', within=ST)
rep('        write_state(out);\n#if HARDEN\n        hz_out_guard(out);\n#endif\n        return VIOBENCH_STATUS_OK;\n    }\n',
    '#if OR\n        or_step();\n#endif\n        write_state(out);\n#if HARDEN\n        hz_out_guard(out);\n#endif\n        return VIOBENCH_STATUS_OK;\n    }\n', within=ST)
rep('    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP)', '#if OR\n    or_k++;\n#endif\n    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP)', within=ST)
rep('    write_state(out);\n#if HARDEN\n    hz_out_guard(out);\n#endif\n    if (GATE_DEBUG', '#if OR\n    or_step();\n#if OR_COR || OR_SLAM || OR_DIAG\n    if ((or_k & 63) == 63) or_report();\n#elif OR_PRUNE\n    if ((or_k & 63) == 63) or_report();\n#endif\n#endif\n    write_state(out);\n#if HARDEN\n    hz_out_guard(out);\n#endif\n    if (GATE_DEBUG', within=ST)
rep('#define PIXEL_STD 0.6\n#define FC_RMAX 0.6\n', '#ifndef PIXEL_STD\n#define PIXEL_STD 0.6\n#endif\n#ifndef FC_RMAX\n#define FC_RMAX 0.6\n#endif\n')
open(out, 'w').write(s)
