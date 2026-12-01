#!/bin/bash
# batch.sh FILE : each line "NAME|DEFS|SRC|SETS" -> cand.sh (one after the other)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst
while IFS='|' read -r n d s t; do [ -z "$n" ] && continue; [[ "$n" == \#* ]] && continue
  bash $H/r7tools/cand.sh "$n" "$d" "${s:-r6.c}" "${t:-heldout}" 2>&1 | grep -v "^waiting\|^lock" ; done < "$1"
