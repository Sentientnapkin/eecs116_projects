#!/bin/bash
# eval_arms.sh ARM... : agents/eval_set.sh on heldout_s3 for each arm wasm (tag r7_ARM)
A=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents
for t in "$@"; do bash $A/eval_set.sh $A/exp/r7-depthoracle/$t.wasm r7_$t 2>&1 | tail -1; done
