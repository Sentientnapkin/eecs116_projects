#!/bin/bash
# lists.sh : flight lists (zip paths): heldout_s3 (52), twin120 (120 unique ids, s3match), hard/stress (19: agile2, agile_a, fast)
H=/mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r5-deadskip; A=$H/../..
grep -v '^#' $A/sets/heldout_s3.txt | tr -d '\r' | sed '/^$/d' | sed "s|^|$HOME/data/s3match/|; s|\$|.zip|" > $H/tools/heldout52.list
cut -f2 $A/../stage3/twin/twin120.txt | tr -d '\r' | sort -u | sed "s|^|$HOME/data/s3match/|; s|\$|.zip|" > $H/tools/twin120.list
ls ~/data/agile2/*.zip ~/data/agile_a/*.zip ~/data/fast/*.zip > $H/tools/hard.list
wc -l $H/tools/*.list; ls $(cat $H/tools/*.list) | wc -l
