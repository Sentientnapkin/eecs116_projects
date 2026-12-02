#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p1a_spikes
export POOL=val749 WK=40
for n in ctl rc40 rc40nb55 rc40ob55nb55 rc40ob50nb50; do ./ev.sh ${n}_r0; done
touch conf.done
