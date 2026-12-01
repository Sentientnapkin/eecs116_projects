#!/bin/bash
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
export WASMS="$H/r4-vscexact.wasm $H/r5-deadskip.wasm $H/r5kc.wasm"
bash $H/tools/par5.sh ~/data/agents/r5v_h52 $H/tools/heldout52.list
source ~/.venv/bin/activate; cd /tmp; python3 $H/tools/vana5.py ~/data/agents/r5v_h52
