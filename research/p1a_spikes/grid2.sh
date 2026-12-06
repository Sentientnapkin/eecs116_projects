#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
run(){ n=$1; shift; ./bld.sh $n "$*"; for k in 0 1 2; do ./ev.sh ${n}_r$k; done; }
run rc40nb60 P1A_ROWCAP=40 P1A_NETB=6.0e6
run rc40nb55 P1A_ROWCAP=40 P1A_NETB=5.5e6
run rc40ob60 P1A_ROWCAP=40 P1A_OPTB=6.0e6
run rc40ob55 P1A_ROWCAP=40 P1A_OPTB=5.5e6
run rc40ob55nb55 P1A_ROWCAP=40 P1A_OPTB=5.5e6 P1A_NETB=5.5e6
run rc44ob55nb55 P1A_ROWCAP=44 P1A_OPTB=5.5e6 P1A_NETB=5.5e6
run rc40ds30 P1A_ROWCAP=40 P1A_DESYNC=30
run rc40ob50nb50 P1A_ROWCAP=40 P1A_OPTB=5.0e6 P1A_NETB=5.0e6
touch grid2.done
