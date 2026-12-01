#!/bin/bash
# mk.sh OUT.wasm [EXTRA -D flags] : origin/main snace_vsc solution.c -> r1/r2 patches -> vsc fix-up -> r4 VVP (= r4.c)
#   -> r5 KLT template cache (= r5.c) -> r7 oracle depth hook (tools/patch_dep.py + GT table or_tab_h52.h) -> r7.c -> wasm.
# r5kc = R5_PRE=0 (always passed here). ODEP=0 (default) is the reference build.
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-depthoracle
cd $H
python3 tools/patch_upd.py src/solution.c /tmp/r7dep_1.c > /dev/null
python3 tools/patch_gate.py /tmp/r7dep_1.c /tmp/r7dep_2.c > /dev/null
python3 tools/patch_s.py /tmp/r7dep_2.c /tmp/r7dep_3.c > /dev/null
python3 tools/patch_vsc.py /tmp/r7dep_3.c /tmp/r7dep_4.c > /dev/null
python3 tools/patch_vvp.py /tmp/r7dep_4.c /tmp/r7dep_5.c > /dev/null
cmp /tmp/r7dep_5.c r4.c   # = r4-vscexact/r4.c
python3 tools/patch_kc.py r4.c /tmp/r7dep_6.c > /dev/null
cmp /tmp/r7dep_6.c r5.c   # = r5-deadskip/r5.c
python3 tools/patch_dep.py r5.c or_tab_h52.h r7.c > /dev/null
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
bash bld.sh r7.c "$1" "-DR5_PRE=0 $2" "${F2X-$F2}"
