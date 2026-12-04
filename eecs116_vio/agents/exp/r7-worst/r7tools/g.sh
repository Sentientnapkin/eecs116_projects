f=$(ls ~/data/agents/r7d/$1/report-dbg/logs/*/stderr.txt); grep "^R7" $f | awk -v a=$2 -v b=$3 -v s="$4" '$2>=a && $2<=b && (s=="" || index(s,$3))' | cut -c1-150
