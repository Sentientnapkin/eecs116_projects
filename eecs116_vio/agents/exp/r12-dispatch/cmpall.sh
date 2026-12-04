#!/bin/bash
# cmpall.sh DIR "REF CAND" ... : cmp.py summary line per pair
source ~/.venv/bin/activate; D=$1; shift
for c in "$@"; do python /mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r10-realgate/cmp.py $D $c | tail -${N:-1}; done
