#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
while [ ! -f logs/step3a.done ]; do sleep 30; done
./ev.sh a2half val90; touch logs/a2half.done
