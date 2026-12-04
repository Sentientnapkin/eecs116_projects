grep -l "^summary" ~/data/agents/${1:-r7n}/*/ev.log 2>/dev/null | wc -l
