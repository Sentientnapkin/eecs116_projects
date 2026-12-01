#!/bin/bash
# mk.sh OUT.wasm [EXTRA -D flags] : origin/main snace_vsc solution.c -> r1/r2 patches -> vsc fix-up -> r4.c -> wasm (WSL)
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r4-vscexact
cd $H
python3 tools/patch_upd.py src/solution.c /tmp/r4vsc_1.c > /dev/null
python3 tools/patch_gate.py /tmp/r4vsc_1.c /tmp/r4vsc_2.c > /dev/null
python3 tools/patch_s.py /tmp/r4vsc_2.c /tmp/r4vsc_3.c > /dev/null
python3 tools/patch_vsc.py /tmp/r4vsc_3.c /tmp/r4vsc_4.c > /dev/null
python3 tools/patch_vvp.py /tmp/r4vsc_4.c r4.c > /dev/null
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
bash bld.sh r4.c "$1" "$2" "${F2X-$F2}"
