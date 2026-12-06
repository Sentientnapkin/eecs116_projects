#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/final_accum
python3 mk.py ref "" snace_vsc.c >> logs/build.log 2>&1
sed 's/^#define LV_PSCALE 1.35/#define LV_PSCALE 2.7/' snace_vsc.c > a2damp.c; python3 mk.py a2damp "" a2damp.c >> logs/build.log 2>&1
python3 mk.py a2off "LV_PERIOD=0" snace_vsc.c >> logs/build.log 2>&1
for n in ref a2off a2damp; do ./ev.sh $n val90; done
touch logs/step12.done
