#!/bin/bash
# mk_s3.sh BASE.c OUT.c BLOCK.c : base -> TD dump -> MHS block (before write_state) -> hook after build_pyramid (second occurrence of the vis path)
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
python3 mk_td.py $1 /tmp/s3_a.c || exit 1
python3 - $3 $2 <<'PY' || exit 1
import sys
src=open('/tmp/s3_a.c').read(); B=open(sys.argv[1]).read()
def rep(a,b):
    global src
    assert src.count(a)==1,(a,src.count(a)); src=src.replace(a,b)
rep('static void add_clone(void) {','#if MHL\nstatic void mhx_step(int img);\n#endif\nstatic void add_clone(void) {')
rep('static void write_state(double *out) {',B+'static void write_state(double *out) {')
rep('        build_pyramid(frame, cur); gov_used += GC_PYR;\n#if VVP_DEFER','        build_pyramid(frame, cur); gov_used += GC_PYR;\n#if MHL\n        mhx_step(cur);\n#endif\n#if VVP_DEFER')
open(sys.argv[2],'w').write(src)
PY
