for d in ~/data/agents/${1:-r7g}/*/; do n=$(basename $d); v=$(cat $d/report-dbg/logs/*/stderr.txt 2>/dev/null | grep "^R7G" | head -1); echo "$n $v"; done
