#!/bin/bash
# waitfor.sh NAME [MAXSEC=590] : wait until results/NAME.json exists
R=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r6-ate/results
n=0; while [ ! -f "$R/$1.json" ] && [ $n -lt ${2:-590} ]; do sleep 10; n=$((n+10)); done
ls "$R" | sed 's/__.*//' | tr '\n' ' '
