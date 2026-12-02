"""mkprof.py IN.c OUT.c : insert host marks (phase id = start of phase; 99 = other). ids:
1 imu/prop 2 lc_step(net/lc) 3 pyramid 4 vvp_finish 5 vvp_collect 6 track_all(KLT) 7 edge_track 8 msckf_update(other) 9 add_clone/record/zupt
10 remove_oldest_clone 11 detect(corner refill) 12 edge_detect(lines) 13 map 14 ns_do micro-steps 15 write/hz 20 build_rows(QR) 21 update(EKF)"""
import sys
s=open(sys.argv[1]).read()
def rep(a,b,c=1):
    global s
    n=s.count(a); assert n==c,(a[:70],n); s=s.replace(a,b)
hdr='__attribute__((import_module("env"), import_name("mark"))) extern void mark(int id, int val);\n#define MK(i) mark(i,0)\n'
rep('static int build_rows(Obs *batch, int nbatch) {','static int build_rows(Obs *batch, int nbatch) {',1)
# wrappers before iterated msckf_update (first msckf_update def)
i=s.index('\n#if ITER_UPD > 1\n',s.index('static int build_rows(Obs *batch, int nbatch) {'))+1
wr='static int build_rows_w(Obs*b,int n){MK(20);int r=build_rows(b,n);MK(8);return r;}\n#define build_rows build_rows_w\nstatic int update_w(const double *r,const double *H,int k,double nz,double g){MK(21);int x=update(r,H,k,nz,g);MK(8);return x;}\n#define update update_w\n'
s=s[:i]+wr+s[i:]
rep('    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();\n    if (imu_count) imu_measurements(imu, imu_count);',
    '    MK(1); for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();\n    if (imu_count) imu_measurements(imu, imu_count); MK(99);')
rep('    } else if (NET_SLICE || !(TC_POST && tc_nanch > 0))\n    lc_step(frame, imu, imu_count);\n    tc_rows = 0;\n    vision(frame);',
    '    } else if (NET_SLICE || !(TC_POST && tc_nanch > 0))\n    { MK(2); lc_step(frame, imu, imu_count); MK(99); }\n    tc_rows = 0;\n    vision(frame); MK(99); mark(145,tc_rows); mark(139,gov_nb); mark(143,(int)(gov_used/1000)); mark(146,frames_since_clone); mark(147,nlost); mark(148,nclones);')
rep('        build_pyramid(frame, cur); gov_used += GC_PYR;\n#if VVP_DEFER\n        if (vvp_pending2 && --vvp_pending2 == 0) vvp_finish();\n        if (vvp_pending && --vvp_pending == 0) { vvp_collect(cur); vvp_pending2 = VVP_DEFER2; }',
    '        MK(3); build_pyramid(frame, cur); gov_used += GC_PYR; MK(99);\n#if VVP_DEFER\n        if (vvp_pending2 && --vvp_pending2 == 0) { MK(4); vvp_finish(); MK(99); }\n        if (vvp_pending && --vvp_pending == 0) { MK(5); vvp_collect(cur); MK(99); vvp_pending2 = VVP_DEFER2; }')
rep('        track_all(prev, cur, Rwc_now);\n        gov_used += gov_klt_cnt * GC_KLT;\n#if EDGE\n        if (edge_on()) { double Rr[9]; m3tmul(Rwc_now, Rwc_prev, Rr); edge_track_all(cur, Rr);',
    '        MK(6); track_all(prev, cur, Rwc_now); MK(99);\n        gov_used += gov_klt_cnt * GC_KLT;\n#if EDGE\n        if (edge_on()) { double Rr[9]; m3tmul(Rwc_now, Rwc_prev, Rr); MK(7); edge_track_all(cur, Rr); MK(99);')
rep('            add_clone(); record_observations();\n#if EDGE\n            edge_record();\n#endif\n            vision_zupt(); cloned = 1;',
    '            MK(9); add_clone(); record_observations();\n#if EDGE\n            edge_record();\n#endif\n            vision_zupt(); cloned = 1; MK(99);')
rep('        if (nb) { cur_rw = rw; msckf_update(batch, nb); gov_used += GC_BATCH + rw * GC_ROW; }\n        remove_oldest_clone();',
    '        if (nb) { cur_rw = rw; MK(8); msckf_update(batch, nb); MK(99); gov_used += GC_BATCH + rw * GC_ROW; }\n        MK(10); remove_oldest_clone(); MK(99);')
rep('        if (nb) { cur_rw = rw; msckf_update(batch, nb); gov_used += GC_BATCH + rw * GC_ROW; }\n    }\n    tc_rows = rw;',
    '        if (nb) { cur_rw = rw; MK(8); msckf_update(batch, nb); MK(99); gov_used += GC_BATCH + rw * GC_ROW; }\n    }\n    tc_rows = rw;')
rep('        detect(cur);\n        gov_used += gov_ncell * GC_CELL;\n#if EDGE','        MK(11); detect(cur); MK(99);\n        gov_used += gov_ncell * GC_CELL;\n#if EDGE')
rep('edge_detect(cur); gov_used += EDGE_GCDET; }','MK(12); edge_detect(cur); MK(99); gov_used += EDGE_GCDET; }')
rep('{ map_relocalize(1); gov_maptries--;','{ MK(13); map_relocalize(1); MK(99); gov_maptries--;')
rep('if (!NS_DOFN(ns_pos)) break; ns_pos++; }','MK(14); { int r_ = NS_DOFN(ns_pos); MK(99); if (!r_) break; } ns_pos++; }')
rep('#if HARDEN\n    hz_watch();\n#endif\n    write_state(out);','#if HARDEN\n    hz_watch();\n#endif\n    MK(15); write_state(out);')
rep('    if (GATE_DEBUG == 2) { out[0]','    MK(99); if (GATE_DEBUG == 2) { out[0]')
# header after includes: insert before first static
s=hdr+s
open(sys.argv[2],'w').write(s)
