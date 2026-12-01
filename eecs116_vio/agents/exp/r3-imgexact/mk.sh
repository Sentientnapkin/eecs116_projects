#!/bin/bash
# mk.sh OUT.wasm [EXTRA -D flags] : origin/main base_sn.c -> patches -> r2.c -> wasm (WSL; flags.txt defines + F2 compiler flags)
set -e
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r3-imgexact
cd $H
python3 tools/patch_upd.py src/base_sn.c /tmp/r3ie_1.c > /dev/null
python3 tools/patch_gate.py /tmp/r3ie_1.c /tmp/r3ie_2.c > /dev/null
python3 tools/patch_s.py /tmp/r3ie_2.c r3.c > /dev/null
F2="-mllvm -disable-lsr -mllvm -unroll-threshold=3000 -mllvm -unroll-max-count=16 -mllvm -inline-threshold=1000"
bash bld.sh r3.c "$1" "$2" "${F2X-$F2}"
