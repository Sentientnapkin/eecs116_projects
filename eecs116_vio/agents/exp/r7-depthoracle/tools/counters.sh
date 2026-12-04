#!/bin/bash
# counters.sh TAG : ODEP flight-match and depth-row counters from the guest stderr of an eval_set.sh run
O=~/data/agents/es_${1}__heldout_s3
echo "match lines: $(grep -rh 'ODEP match' $O --include=stderr.txt | wc -l), unmatched: $(grep -rh 'ODEP match -1' $O --include=stderr.txt | wc -l)"
for f in $(find $O -name stderr.txt); do grep ' rows' $f | tail -1; done | awk '{s+=$2; tm+=$4; se+=$6; v+=$8; r+=$10} END {printf "steps %d tmiss %d seen %d valid %d rows %d (valid/seen %.2f)\n", s, tm, se, v, r, v/se}'
