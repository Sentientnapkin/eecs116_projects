#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/green_gov
while [ ! -f logs/p1.done ]; do sleep 20; done
for n in iA5 iAU iO5 iOU; do ./ev.sh $n val90; done
touch logs/p2.done
