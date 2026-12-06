#!/bin/bash
# ev.sh BUILD POOLDIR TAG [workers] : eval -> evals/TAG/ (logs kept), res/TAG.json ; done marker res/TAG.done
R=/data/backups/rganapa/Sebastian/eecs116_projects/research; W=$R/f4_super
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
[ -f $W/res/$3.done ] && exit 0
while [ $(cut -d. -f1 /proc/loadavg) -gt 300 ]; do sleep 60; done
cd /data/backups/rganapa/Sebastian/gen3 && /data/backups/rganapa/Sebastian/venv-teacher/bin/python -B evalpool.py f4_$3 $W/builds/$1/solution.wasm $2 ${4:-30} > $W/logs/$3.log 2>&1
cp evals/f4_$3__$(basename $2).json $W/res/$3.json && touch $W/res/$3.done
