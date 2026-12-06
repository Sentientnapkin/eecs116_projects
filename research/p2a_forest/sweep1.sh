#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/p2a_forest
./cfg.sh ctl "" val90 "0 1 2"
./cfg.sh ep15 "EP_ON=1 EP_PX=1.5" val90
./cfg.sh ep10 "EP_ON=1 EP_PX=1.0" val90
./cfg.sh ep30 "EP_ON=1 EP_PX=3.0" val90
./cfg.sh ep15l1 "EP_ON=1 EP_PX=1.5 EP_LAG=1" val90
./cfg.sh ep15l4 "EP_ON=1 EP_PX=1.5 EP_LAG=4" val90
./cfg.sh a2g60 "LV_PLIVE=60" val90
./cfg.sh a2g30 "LV_PLIVE=30" val90
./cfg.sh a2g100 "LV_PLIVE=100" val90
touch sweep1.done
