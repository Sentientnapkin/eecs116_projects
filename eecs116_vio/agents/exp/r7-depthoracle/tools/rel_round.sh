#!/bin/bash
# rel_round.sh BUILD_ARMS... -- EVAL_ARMS... : build (under heavy.sh) then eval_set on heldout_s3 (tags r7_<arm>)
A=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents; H=$A/exp/r7-depthoracle
B=(); while [ "$1" != "--" ]; do B+=("$1"); shift; done; shift
bash $A/heavy.sh bash $H/tools/build_arms.sh "${B[@]}" 2>&1 | grep -v lock
bash $H/tools/eval_arms.sh "$@"
