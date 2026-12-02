#!/bin/bash
# mk_all.sh BASE.c OUT.c : base -> TD dump -> MHY block -> SP ring/OC_YAW -> MHY guardrails
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/po_msckf
python3 mk_td.py $1 /tmp/po_a.c || exit 1
python3 - <<'PY' || exit 1
src=open('/tmp/po_a.c').read(); B=open('trackb/c/mhy_block.c').read()
def rep(a,b):
    global src
    assert src.count(a)==1,(a,src.count(a)); src=src.replace(a,b)
rep('static void add_clone(void) {',B+'static void add_clone(void) {')
rep('        build_pyramid(frame, cur); gov_used += GC_PYR;\n#if VVP_DEFER','        build_pyramid(frame, cur); gov_used += GC_PYR;\n#if MHY\n        mh_step(cur);\n#endif\n#if VVP_DEFER')
open('/tmp/po_b.c','w').write(src)
PY
python3 mk_po.py /tmp/po_b.c /tmp/po_c.c || exit 1
cp /tmp/po_c.c $2; python3 - <<PY
import re
exec(open('patch_b.py').read().replace("open('tav_po.c').read()","open('$2').read()").replace("open('tav_po.c','w')","open('$2','w')"))
PY
