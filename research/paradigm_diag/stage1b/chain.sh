#!/bin/bash
# chain.sh : wait for running runb.sh batches, then run the given runb.sh command
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/paradigm_diag/stage1b
while pgrep -f "runb" >/dev/null; do sleep 20; done
exec ./runb.sh "$@"
