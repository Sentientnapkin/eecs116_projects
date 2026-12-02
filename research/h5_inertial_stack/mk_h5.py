"""mk_h5.py BASE OUT : tav_s2.c -> (TD_DUMP) -> startup oracle SU block + hooks. All switches default off."""
import sys,subprocess
H='/data/backups/rganapa/Sebastian/eecs116_projects/research/h5_inertial_stack/'; PO='/data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf/'
subprocess.check_call(['python3',PO+'mk_td.py',sys.argv[1],'/tmp/h5_a.c'])
s=open('/tmp/h5_a.c').read(); B=open(H+'su_block.c').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
D={'SU':0,'SU_TAB':'"'+H+'data/or_tab.bin"','SU_K':30,'SU_MASK':7,'SU_SV':0.05,'SU_SB':0.002,'SU_SA':0.02}
top=''.join('#ifndef %s\n#define %s %s\n#endif\n'%(k,k,v) for k,v in D.items())
rep('#include <wasm_simd128.h>\n','#include <wasm_simd128.h>\n'+top)
rep('static void write_state(double *out) {',B+'static void write_state(double *out) {')
rep('#if TD_DUMP\n    { fprintf(stderr, "Y %d','#if SU\n    su_step();\n#endif\n#if TD_DUMP\n    { fprintf(stderr, "Y %d')
rep('    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();','#if SU\n    su_k++;\n#endif\n    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();')
rep('        initialize(imu, imu_count, t);\n        tc_reset();','        initialize(imu, imu_count, t);\n#if SU\n        su_init(imu);\n#endif\n        tc_reset();')
open(sys.argv[2],'w').write(s)
