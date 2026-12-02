#!/bin/bash
cd /data/backups/rganapa/Sebastian/eecs116_projects/research/inc_slam
./reps.sh t0 "INC_SLAM=0" &
./reps.sh rq "INC_SLAM=1 SL_NS=8 SL_EVERY=4 SL_REACQ=1" &
wait; touch logs/q3.done
