#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2d_marg
for n in a3 a4; do for k in 0 1 2; do ./ev.sh ${n}_r$k val90; done; done
touch logs/stage2.done
