#!/bin/bash
# clean.sh : rebuild both candidates in a fresh workspace and print the sha256s
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
rm -rf ~/ws_r5dead_clean; export WS=ws_r5dead_clean
bash $H/mk.sh /tmp/r5c_full.wasm && bash $H/mk.sh /tmp/r5c_kc.wasm "-DR5_PRE=0"
sha256sum /tmp/r5c_full.wasm /tmp/r5c_kc.wasm $H/r5-deadskip.wasm $H/r5kc.wasm
