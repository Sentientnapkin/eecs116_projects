#!/bin/bash
# grid1: variants x 3 reps on val90
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
run(){ n=$1; shift; ./bld.sh $n "$*"; for k in 0 1 2; do ./ev.sh ${n}_r$k; done; }
run rc52 P1A_ROWCAP=52
run rc48 P1A_ROWCAP=48
run rc44 P1A_ROWCAP=44
run rc40 P1A_ROWCAP=40
run rc36 P1A_ROWCAP=36
run ds30 P1A_DESYNC=30
run sat50 P1A_SAT=50
run rc44ds30sat50 P1A_ROWCAP=44 P1A_DESYNC=30 P1A_SAT=50
touch grid1.done
