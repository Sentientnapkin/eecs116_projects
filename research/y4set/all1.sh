#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/y4set
for a in Y N YN; do for b in g5 fc2; do ./run.sh $a $b; done; done
touch logs/stage1.done
