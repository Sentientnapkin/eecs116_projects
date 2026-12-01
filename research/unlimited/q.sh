#!/bin/bash
# q.sh names... : eval sequentially on val90
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/unlimited
for n in "$@"; do ./ev.sh $n ${POOL:-val90}; done
