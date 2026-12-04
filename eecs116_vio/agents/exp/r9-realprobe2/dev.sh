#!/bin/bash
# dev.sh EP... : rebuild the debug wasm and print the raw regression output on the given episodes (development helper)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents
DEFS="DEBUGX=1 $XDEFS" bash $H/exp/r9-realprobe2/build.sh debug 2>&1 > /tmp/r9dev_build.log 2>&1 || { tail -20 /tmp/r9dev_build.log; exit 1; }; grep -v PROBEF /tmp/r9dev_build.log | tail -2
eps=""; for n in "$@"; do eps="$eps $HOME/data/r9test/$n.zip"; done
bash $H/heavy.sh bash $H/exp/r9-realprobe2/quick.sh $HOME/ws_r9/r9_debug.wasm $eps 2>&1 | grep -E "==|RAWF|RAWM vf|${GREPX:-XXXX}"
