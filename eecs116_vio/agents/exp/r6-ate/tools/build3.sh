#!/bin/bash
# build3.sh : candidate (R5_KC + R5_PRE), KC-only, and the refactor with both off (klt_tmpl only)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
set -e
bash $H/mk.sh $H/r5-deadskip.wasm
bash $H/mk.sh $H/r5kc.wasm "-DR5_PRE=0"
bash $H/mk.sh $H/r5off.wasm "-DR5_PRE=0 -DR5_KC=0"
source ~/.venv/bin/activate; for w in r5-deadskip r5kc r5off; do viobench check $H/$w.wasm | tail -1; done
