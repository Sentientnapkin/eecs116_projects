#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2b_rotation
for v in t08 t12; do for k in 0 1 2; do ./ev.sh ${v}_r$k val90; done; done; touch logs/run1.done
