#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/velnet_traj
for n in "$@"; do ./ev.sh $n val90; done
