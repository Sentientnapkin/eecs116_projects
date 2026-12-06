#!/usr/bin/env python3
"""Create isolated telemetry-only source/build copy from exact Stage1 anchor source."""
from pathlib import Path
import shutil
out=Path(__file__).resolve().parent/'builds'/'s1freq_instrumented'
source=Path('/data/backups/rganapa/Sebastian/gen3/agents/anchors/base_sn.c')
cmake=Path('/data/backups/rganapa/Sebastian/eecs116_projects/research/single_model/linejac/CMakeLists.txt')
s=source.read_text()
s=s.replace('static void lc_begin(const uint8_t *frame, const double *imu, int n) { /* frame 0 (init step) */', '''#ifdef FREQ_DEBUG
static int freq_launch_id, freq_update_count;
static double freq_arrival_t;
#endif
static void lc_begin(const uint8_t *frame, const double *imu, int n) { /* frame 0 (init step) */
#ifdef FREQ_DEBUG
    freq_launch_id++; freq_update_count = 0;
    fprintf(stderr, "FREQ event=launch id=%d frame=%d arrival_s=%.6f imu_last_s=%.6f\\n", freq_launch_id, frame_no, freq_arrival_t, n ? imu[(n-1)*7] : -1.0);
#endif''')
s=s.replace('int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {', '''int32_t step(double t, const uint8_t *frame, const double *imu, int32_t imu_count, double *out) {
#ifdef FREQ_DEBUG
    freq_arrival_t = t;
    fprintf(stderr, "FREQ event=arrival frame=%d t=%.6f imu_count=%d\\n", initialized ? frame_no + 1 : 0, t, imu_count);
#endif''')
s=s.replace('if (!NS_DOFN(ns_pos)) break; ns_pos++;', '''if (!NS_DOFN(ns_pos)) break;
#ifdef FREQ_DEBUG
            fprintf(stderr, "FREQ event=microstep id=%d frame=%d pos=%d units=%d\\n", freq_launch_id, frame_no, ns_pos, units);
#endif
            ns_pos++;''')
needle='        lc_applied = 1;'
# Instrument both VKC and standard measurement branches.
s=s.replace(needle, '''#ifdef FREQ_DEBUG
        freq_update_count++;
        fprintf(stderr, "FREQ event=complete id=%d frame=%d arrival_s=%.6f updates=%d\\n", freq_launch_id, frame_no, freq_arrival_t, freq_update_count);
#endif
'''+needle)
(out/'src').mkdir(parents=True,exist_ok=True)
(out/'src'/'solution.c').write_text(s)
shutil.copy(cmake,out/'src'/'CMakeLists.txt')
print(out/'src'/'solution.c')
