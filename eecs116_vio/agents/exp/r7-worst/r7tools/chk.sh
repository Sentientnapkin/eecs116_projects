for d in ~/data/agents/r7n/*/; do echo "$(basename $d) $(ls $d/report-dbg/logs/*/stderr.txt 2>/dev/null | wc -l) $(tail -1 $d/ev.log 2>/dev/null | cut -c1-80)"; done | head -20
