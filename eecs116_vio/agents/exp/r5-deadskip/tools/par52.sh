#!/bin/bash
# par52.sh : per-frame poses + fuel (prof.py) on the 52 heldout_s3 flights for the committed snace_vsc.wasm, the local
# rebuild and the candidate, bitwise comparison (cmp.py), then eval_set.sh for base_vsc and r4-vscexact. Sequential.
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip
A=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents
source ~/.venv/bin/activate
F=${FL:-$(grep -v '^#' $A/sets/heldout_s3.txt | tr -d '\r' | sed '/^$/d')}
for w in ${WL:-vsc:src/snace_vsc.wasm loc:base_local.wasm r4:r4-vscexact.wasm}; do
  n=${w%%:*}; J=8 bash $H/tools/prof.sh $H/${w#*:} ~/data/agents/${P:-r4p}_$n $F > /dev/null 2>&1; echo "prof $n done $(date +%T)"
done
cd /tmp
python3 $H/tools/cmp.py ~/data/agents/${P:-r4p}_vsc ~/data/agents/${P:-r4p}_loc > $H/${P:-r4p}_local_vs_committed.txt
python3 $H/tools/cmp.py ~/data/agents/${P:-r4p}_vsc ~/data/agents/${P:-r4p}_r4 > $H/${P:-r4p}_r4_vs_committed.txt
tail -1 $H/${P:-r4p}_local_vs_committed.txt; tail -1 $H/${P:-r4p}_r4_vs_committed.txt
[ -n "$NOEVAL" ] || { bash $A/eval_set.sh $H/src/snace_vsc.wasm base_vsc; bash $A/eval_set.sh $H/r4-vscexact.wasm r4-vscexact; }
