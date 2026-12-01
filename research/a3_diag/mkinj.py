"""mkinj.py OUT.c : velnet_traj/srcs/vA.c + table injection: vt_run() returns the python-side prediction (mu body vel, logvar) for frame ib from an embedded table instead of running the C net."""
import sys
s = open('/data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj/srcs/vA.c').read()
blk = r'''
#ifndef VTINJ_TAB
#define VTINJ_TAB "/dev/null"
#endif
static const unsigned char vi_blob[] = {
#embed VTINJ_TAB
};
static int vi_off = -1, vi_N, vi_fb, vi_hit;
static void vi_init(const double *imu) {
    vi_off = -1; if (sizeof vi_blob < 4) return; int n; memcpy(&n, vi_blob, 4);
    for (int i = 0; i < n; i++) {
        double key[3]; memcpy(key, vi_blob + 4 + 32 * i, 24);
        if (fabs(imu[1] - key[0]) < 1e-7 && fabs(imu[2] - key[1]) < 1e-7 && fabs(imu[3] - key[2]) < 1e-7) {
            int off; memcpy(&vi_N, vi_blob + 4 + 32 * i + 24, 4); memcpy(&off, vi_blob + 4 + 32 * i + 28, 4); vi_off = 4 + 32 * n + 4 * off; return; }
    }
    fprintf(stderr, "VINJ nomatch\n");
}
static int vi_lookup(int ib, float *o) {
    if (vi_off < 0 || ib < 0 || ib >= vi_N) return 0;
    memcpy(o, vi_blob + vi_off + 24 * ib, 24); if (o[0] != o[0]) return 0; return 1;
}
'''
a = 'static void vt_run(void) {\n'; assert s.count(a) == 1; s = s.replace(a, blk + a)
s = s.replace('static void vt_hist_reset(void)', 'static void vi_init(const double *imu);\nstatic void vt_hist_reset(void)', 1)
b = '    vt_prep(); vt_forward();\n}'; assert s.count(b) == 1
s = s.replace(b, '    { float o[6]; if (vi_lookup(ib, o)) { memcpy(vt_out, o, sizeof o); vi_hit++; return; } vi_fb++; fprintf(stderr, "VINJ fallback ib=%d\\n", ib); }\n' + b)
c = '    vt_slot_t *sl = &vt_ring[vt_n & 31]; double fs[3] = {0, 0, 0}, gs[3] = {0, 0, 0};\n'; assert s.count(c) == 1
s = s.replace(c, '    if (vt_n == 0) vi_init(imu);\n' + c)
open(sys.argv[1], 'w').write(s)
