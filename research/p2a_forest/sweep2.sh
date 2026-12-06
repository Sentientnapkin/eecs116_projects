#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest
while [ ! -f sweep1.done ]; do sleep 20; done
./cfg.sh gr1 "GR_ON=1 GR_NB=5 GR_V=0.10 GR_R=0.010" val90
./cfg.sh gr2 "GR_ON=1 GR_NB=5 GR_V=0.05 GR_R=0.005" val90
./cfg.sh gr3 "GR_ON=1 GR_NB=8 GR_NC=6 GR_V=0.05 GR_R=0.005" val90
./cfg.sh gr4 "GR_ON=1 GR_NB=3 GR_V=0.03 GR_R=0.003" val90
touch sweep2.done
