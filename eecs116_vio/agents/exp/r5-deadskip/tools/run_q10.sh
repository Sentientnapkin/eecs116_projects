#!/bin/bash
# run_q10.sh : quick fuel/parity check on the 10 heldout_s3 flights with the highest r4 peak
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
for f in s3v3te-ro-9300636 s3va-ro-9010175 s3te-ro-9010716 s3v3te-ro-9300648 s3va-fo-9010469 s3v3te-ro-9300784 s3v3te-ro-9300741 s3va-ro-9010113 s3v3te-ro-9300867 s3te-ro-9010728; do echo ~/data/s3match/$f.zip; done > /tmp/r5q10.list
export WASMS="$H/r4-vscexact.wasm $H/r5-deadskip.wasm $H/r5kc.wasm $H/r5off.wasm"
J=10 bash $H/tools/par5.sh ~/data/agents/r5v_q10 /tmp/r5q10.list
source ~/.venv/bin/activate; cd /tmp; python3 $H/tools/vana5.py ~/data/agents/r5v_q10
