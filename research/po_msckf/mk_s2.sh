#!/bin/bash
# mk_s2.sh BASE.c OUT.c BLOCK.c : base -> TD dump -> MHL block (before write_state) -> hook
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
python3 mk_td.py $1 /tmp/s2_a.c || exit 1
python3 - $3 $2 <<'PY' || exit 1
import sys
src=open('/tmp/s2_a.c').read(); B=open(sys.argv[1]).read()
def rep(a,b):
    global src
    assert src.count(a)==1,(a,src.count(a)); src=src.replace(a,b)
rep('static void write_state(double *out) {',B+'static void write_state(double *out) {')
rep('#if TD_DUMP\n    { fprintf(stderr, "Y %d','#if MHL\n    mhl_step();\n#endif\n#if TD_DUMP\n    { fprintf(stderr, "Y %d')
open(sys.argv[2],'w').write(src)
PY
