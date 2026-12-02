#!/bin/bash
# launch.sh : wait until 1-min load < 60 (sustained 2 checks), then start sweeps A (2 parallel) and B (3 parallel); eval workers adapt to keep load < 150
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/s1_sweeps
export TMPDIR=/tmp HF_HOME=/data/backups/rganapa/Sebastian/tmp/hf HF_DATASETS_CACHE=/data/backups/rganapa/Sebastian/tmp/hf
PY=/data/backups/rganapa/Sebastian/venv-teacher/bin/python
ok=0; while [ $ok -lt 2 ]; do l=$(cut -d. -f1 /proc/loadavg); if [ $l -lt 60 ]; then ok=$((ok+1)); else ok=0; fi; sleep 20; done
nohup setsid $PY -B sweepA.py 2 > logs/A.log 2>&1 &
nohup setsid $PY -B sweepB.py 500 3 > logs/B.log 2>&1 &
echo launched > launched.flag
