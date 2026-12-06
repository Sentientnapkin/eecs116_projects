#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
run(){ n=$1; g=$2; shift; shift; GOVB=$g ./bld.sh $n "$*"; for k in 0 1 2; do ./ev.sh ${n}_r$k; done; }
run cal35 3.5e6 P1A_CAL=1
run cal40 4.0e6 P1A_CAL=1
export POOL=val749 WK=40
for n in st60 cal45 cal40; do ./ev.sh ${n}_r0; done
touch grid4.done
