import hashlib,json,subprocess,time
from pathlib import Path
G=Path('/data/backups/rganapa/Sebastian/gen3'); R=G/'research/round4_20261127/fuel'; A=G/'agents/anchors'
src=Path('eecs116_vio/agents/exp/r2-fuelexact/r2.c').read_text()
def rep(old,new,count=1):
 global src
 n=src.count(old)
 if n!=count: raise SystemExit(f'profile instrumentation source mismatch: expected {count} instances, got {n}: {old[:100]!r}')
 src=src.replace(old,new)
# A source-matched component trace. Marker IDs 0-5: entry/IMU; 6-18: vision/net; 21-33: visual components.
rep('int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {',
    'int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {\n#ifdef R4PROF\n    mark(0);\n#endif')
rep('    imu = hz_filter(imu, &imu_count);','    imu = hz_filter(imu, &imu_count);\n#ifdef R4PROF\n    mark(1);\n#endif',1)
rep('    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);',
    '#ifdef R4PROF\n    mark(19);\n#endif\n    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n#ifdef R4PROF\n    mark(3);\n#endif',1)
rep('    if (COVPROP) propagate_cov();','    if (COVPROP) propagate_cov();\n#ifdef R4PROF\n    mark(4);\n#endif',1)
rep('    if (imu_count) imu_measurements(imu, imu_count);','    if (imu_count) imu_measurements(imu, imu_count);\n#ifdef R4PROF\n    mark(5);\n#endif',1)
rep('    tc_rows = 0;\n    vision(frame);','    tc_rows = 0;\n#ifdef R4PROF\n    mark(6); mark(7);\n#endif\n    vision(frame);\n#ifdef R4PROF\n    mark(18);\n#endif',1)
rep('        for (int u = 0; u < units && lc_active && !lc_applied && ns_pos < NS_STEPS; u++) { if (NS_DELAY && ns_pos >= 16 && lc_frame < LC_K + NS_DELAY) break; if (!NS_DOFN(ns_pos)) break; ns_pos++; }',
    '#ifdef R4PROF\n        mark(16);\n#endif\n        for (int u = 0; u < units && lc_active && !lc_applied && ns_pos < NS_STEPS; u++) { if (NS_DELAY && ns_pos >= 16 && lc_frame < LC_K + NS_DELAY) break; if (!NS_DOFN(ns_pos)) break; ns_pos++; }\n#ifdef R4PROF\n        mark(17);\n#endif',1)
rep('        build_pyramid(frame, cur); gov_used += GC_PYR;',
    '#ifdef R4PROF\n        mark(21);\n#endif\n        build_pyramid(frame, cur);\n#ifdef R4PROF\n        mark(22);\n#endif\n        gov_used += GC_PYR;',2)
rep('        track_all(prev, cur, Rwc_now);',
    '#ifdef R4PROF\n        mark(23);\n#endif\n        track_all(prev, cur, Rwc_now);\n#ifdef R4PROF\n        mark(24);\n#endif',2)
rep('    int cap = GOV_FREE_ROW ? 100000 : gov_rows_cap(); if (cap > ROWCAP) cap = ROWCAP;',
    '#ifdef R4PROF\n    mark(25);\n#endif\n    int cap = GOV_FREE_ROW ? 100000 : gov_rows_cap(); if (cap > ROWCAP) cap = ROWCAP;',1)
rep('    tc_rows = rw; gov_nb = nb;', '    tc_rows = rw; gov_nb = nb;\n#ifdef R4PROF\n    mark(26);\n#endif',1)
rep('        gov_ncell = 0;\n        detect(cur);\n        gov_used += gov_ncell * GC_CELL;',
    '        gov_ncell = 0;\n#ifdef R4PROF\n        mark(30);\n#endif\n        detect(cur);\n#ifdef R4PROF\n        mark(31);\n#endif\n        gov_used += gov_ncell * GC_CELL;',1)
rep('    if (gov_maptries > 0 && GOV_B - gov_used > GC_MAP) { map_relocalize(1); gov_maptries--; gov_used += GC_MAP; gov_mapdid = 1; }',
    '    if (gov_maptries > 0 && GOV_B - gov_used > GC_MAP) {\n#ifdef R4PROF\n        mark(32);\n#endif\n        map_relocalize(1);\n#ifdef R4PROF\n        mark(33);\n#endif\n        gov_maptries--; gov_used += GC_MAP; gov_mapdid = 1; }',1)
rep('if (nb) { cur_rw = rw; msckf_update(batch, nb); gov_used += GC_BATCH + rw * GC_ROW; }',
    'if (nb) { cur_rw = rw;\n#ifdef R4PROF\n        mark(27);\n#endif\n        msckf_update(batch, nb);\n#ifdef R4PROF\n        mark(29);\n#endif\n        gov_used += GC_BATCH + rw * GC_ROW; }',2)
# Import is compiled only for this isolated diagnostic build.
src='\n#ifdef R4PROF\n__attribute__((import_module("env"), import_name("mark"))) void mark(int);\n#endif\n'+src

needle = "int k = build_rows(batch, nbatch);\n    if (k) update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY);"
rep(needle, "mark(40);\n    int k = build_rows(batch, nbatch);\n    mark(41);\n    if (k) { mark(42); update(rbig, Hbig, k, (PIXEL_STD / fx) * (PIXEL_STD / fx), INFINITY); mark(43); }")
Path('research/fuel_frontier_round3/profile.c').write_text(src)
