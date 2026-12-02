#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
while [ ! -f conf2.done ]; do sleep 10; done
run(){ n=$1; g=$2; shift; shift; GOVB=$g ./bld.sh $n "$*"; for k in 0 1 2; do ./ev.sh ${n}_r$k; done; }
for g in 45 50 55 60 65; do run cal$g ${g:0:1}.${g:1:1}e6 P1A_CAL=1; done
run st60 6.0e6
run st65 6.5e6
touch grid3.done
