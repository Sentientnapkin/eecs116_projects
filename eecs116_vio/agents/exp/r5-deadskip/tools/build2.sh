#!/bin/bash
# build2.sh : the candidate (R5_KC + R5_PRE) and the KC-only stage
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
set -e
bash $H/mk.sh $H/r5-deadskip.wasm
bash $H/mk.sh $H/r5kc.wasm "-DR5_PRE=0"
source ~/.venv/bin/activate; viobench check $H/r5-deadskip.wasm | tail -2; viobench check $H/r5kc.wasm | tail -1
