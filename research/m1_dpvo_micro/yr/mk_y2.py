"""mk_y.py SRC OUT : insert the M1-Y harness into tav.c (YR=0 -> behaviour unchanged)."""
import sys
s=open(sys.argv[1]).read(); B=open('/data/backups/rganapa/Sebastian/eecs116_projects/research/m1_dpvo_micro/yr/yr_block2.c').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep('static void add_clone(void) {',B+'static void add_clone(void) {')
rep('    clones[nclones].id = clone_counter++;\n','    clones[nclones].id = clone_counter++;\n#if YR\n    yr_cfr[clones[nclones].id & 1023] = yr_k;\n#endif\n')
rep('        initialize(imu, imu_count, t);\n','        initialize(imu, imu_count, t);\n#if YR\n        yr_init(imu);\n#endif\n')
rep('    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();','#if YR\n    yr_k++;\n#endif\n    for (int r = 0; r < imu_count; r++) propagate(imu + 7 * r);\n    if (COVPROP) propagate_cov();')
rep('    write_state(out);\n#if HARDEN\n    hz_out_guard(out);\n#endif\n    if (GATE_DEBUG == 2)','#if YR\n    yr_step();\n#endif\n    write_state(out);\n#if HARDEN\n    hz_out_guard(out);\n#endif\n    if (GATE_DEBUG == 2)')
open(sys.argv[2],'w').write(s)
