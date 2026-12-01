source ~/.venv/bin/activate
for n in $(ls ~/data/agents/${D:-r7d}/ | grep -v wasm); do echo "== $n"; python3 /mnt/c/Users/alexa/Projects/eecs_116/eecs116_projects/eecs116_vio/agents/exp/r7-worst/r7tools/dp.py $(ls ~/data/agents/${D:-r7d}/$n/report-dbg/logs/*/stderr.txt); done
